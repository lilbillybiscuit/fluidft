"""DP=4 -> 5 via Grow (JAX backend, POC scope).

Mirror of ``../pytorch/02_dp_grow.py`` on JAX. A spare device joins a
DP training job mid-run; the planner picks ``Grow``, and the backend
rebuilds the ``jax.sharding.Mesh`` with the new device included. The
new rank's parameters are broadcast from an existing replica; JAX's
compiler recompiles the step function on the larger mesh.

Uses 5 devices (4 initial + 1 spare)::

    python examples/jax/02_dp_grow.py

Runs on whatever JAX devices are visible --- GPUs if a CUDA jaxlib is
installed, CPU virtual devices otherwise (set
``XLA_FLAGS="--xla_force_host_platform_device_count=5"`` if you need
the latter).

Scope note: this is inside the JAX POC (DP-only, Replicated axis). For
Sharded (TP) or Staged (PP) Grow, see the Future Work section of the
thesis --- those transitions require re-creating ``NamedSharding``
values and invoking JAX's compiler to re-plan communication, which
works in principle but is not demonstrated here.
"""

from __future__ import annotations

import logging
import time

import numpy as np

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec

import fluidft as flft
from fluidft.compute.axes import Replicated
from fluidft.observe.events import Join
from fluidft.backend.jax import JaxBackend, state_from_params


log = logging.getLogger("02_dp_grow")


WORLD_SIZE = 5
INITIAL_ACTIVE = 4
N_BEFORE = 8
N_AFTER = 8
GROW_STEP = N_BEFORE
HIDDEN = 128
SEED = 1234


# ---- Model -------------------------------------------------------------
def init_params(key: jax.Array, hidden: int) -> dict:
    k1, k2 = jax.random.split(key)
    return {
        "w1": jax.random.normal(k1, (hidden, hidden)) / jnp.sqrt(hidden),
        "w2": jax.random.normal(k2, (hidden, hidden)) / jnp.sqrt(hidden),
    }


def forward(params: dict, x: jax.Array) -> jax.Array:
    return jnp.maximum(x @ params["w1"], 0.0) @ params["w2"]


def loss_fn(params: dict, x, y):
    return jnp.mean((forward(params, x) - y) ** 2)


def make_step(mesh: Mesh):
    """Compile a jit'd step for the given mesh. Re-called after Grow."""
    in_sharding = NamedSharding(mesh, PartitionSpec("dp"))
    param_sharding = NamedSharding(mesh, PartitionSpec())

    @jax.jit
    def step(params, x, y, lr):
        val, grads = jax.value_and_grad(loss_fn)(params, x, y)
        return jax.tree.map(lambda p, g: p - lr * g, params, grads), val

    return step, in_sharding, param_sharding


# ---- Driver ------------------------------------------------------------
def main():
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")

    all_devices = jax.devices()
    if len(all_devices) < WORLD_SIZE:
        raise SystemExit(
            f"need {WORLD_SIZE} JAX devices, have {len(all_devices)}"
        )
    device_type = all_devices[0].platform
    log.info(f"jax.devices: {len(all_devices)} x {device_type}")

    # Phase 1: initial mesh on 4 active devices (rank 4 parked).
    active_devices = all_devices[:INITIAL_ACTIVE]
    mesh = Mesh(np.array(active_devices, dtype=object).reshape((INITIAL_ACTIVE,)),
                ("dp",))
    log.info(f"initial mesh: DP={mesh.shape['dp']}")

    backend = JaxBackend()
    key = jax.random.key(SEED)
    k_init, k_data = jax.random.split(key)
    params = init_params(k_init, HIDDEN)
    step_fn, in_sharding, param_sharding = make_step(mesh)
    params = jax.device_put(params, param_sharding)
    backend.bind_mesh(mesh, params)

    # Typed mesh for fluidft (one Device per initial active rank).
    typed_devs = [
        flft.Device(id=i, type=device_type, mem=16 * 1024**3, flops=4e13, node_id=0)
        for i in range(INITIAL_ACTIVE)
    ]
    typed_mesh = flft.init_typed_mesh(
        device_type=device_type,
        mesh_shape=(INITIAL_ACTIVE,),
        mesh_dim_names=("dp",),
        mesh_dim_types=(Replicated(),),
        devices=typed_devs,
    )
    state = state_from_params(params, typed_mesh)
    assert flft.validate(state).ok
    planner = flft.Planner(policy=flft.Policy.default())

    # Prepare synthetic data for the initial mesh shape.
    def make_data(world: int, sharding: NamedSharding):
        x = jax.random.normal(jax.random.fold_in(k_data, world), (world * 4, HIDDEN))
        y = jax.random.normal(jax.random.fold_in(k_data, world + 10), (world * 4, HIDDEN))
        return jax.device_put(x, sharding), jax.device_put(y, sharding)

    x, y = make_data(INITIAL_ACTIVE, in_sharding)
    lr = 1e-2

    # --- Phase 1: train on DP=4 ---
    losses_before = []
    for step in range(N_BEFORE):
        params, loss = step_fn(params, x, y, lr)
        losses_before.append(float(loss))

    log.info(f"before grow: loss {losses_before[0]:.4f} -> {losses_before[-1]:.4f}")

    # --- Phase 2: inject Join event and grow to DP=5 ---
    new_device = flft.Device(id=INITIAL_ACTIVE, type=device_type,
                             mem=16 * 1024**3, flops=4e13, node_id=0)
    event = Join(device=new_device)
    t0 = time.perf_counter()
    plan = planner.plan(state, event)
    assert isinstance(plan, flft.Grow), f"expected Grow, got {type(plan).__name__}"
    log.info(f"planner chose {type(plan).__name__}")

    # Backend executes the Grow plan: enlarge the mesh, broadcast the
    # source replica's state to the new device.
    backend.quiesce()
    # For Grow we need a mesh that already includes the joiner; give it
    # the full ordered device list.
    all_ids = [d.id for d in all_devices[:WORLD_SIZE]]
    # Update backend.devices before rebuild (it treats them as the
    # candidate pool).
    backend.devices = list(all_devices[:WORLD_SIZE])
    backend.rebuild_groups({
        "survivors": all_ids,
        "axis_name": "dp",
        "axis_size": WORLD_SIZE,
    })

    # Broadcast the current params to the new replica. With a Replicated
    # axis, "broadcast" in JAX reduces to re-sharding the params on the
    # larger mesh --- every replica already holds a complete copy, so the
    # new device just takes a slice equal to the replicated tensor.
    backend.broadcast_state(
        tensor=state.tensors[0],
        src_rank=0,
        dst_ranks=[INITIAL_ACTIVE],
    )

    # Rebuild the jit'd step for the larger mesh.
    new_mesh = backend.mesh
    step_fn, in_sharding, param_sharding = make_step(new_mesh)
    params = jax.device_put(params, param_sharding)

    state = plan.apply(state).new_state
    assert flft.validate(state).ok, "post-grow state is invalid"
    recovery_ms = (time.perf_counter() - t0) * 1e3
    log.info(f"grow took {recovery_ms:.1f} ms")

    # --- Phase 3: train on DP=5 ---
    x, y = make_data(WORLD_SIZE, in_sharding)
    losses_after = []
    for step in range(N_AFTER):
        params, loss = step_fn(params, x, y, lr)
        losses_after.append(float(loss))
    log.info(f"after grow: loss {losses_after[0]:.4f} -> {losses_after[-1]:.4f}")

    # --- Assertions ---
    assert state.mesh.axes[0].size == WORLD_SIZE
    assert not any(l != l for l in losses_before + losses_after)
    # The data distribution changes when the mesh expands (more replicas
    # -> different synthetic input/target batches in this toy), so we
    # don't require losses_after[-1] < losses_before[0]. What we do
    # check is that the post-grow trajectory is itself decreasing.
    assert losses_after[-1] < losses_after[0]

    print("\n========== fluidft JAX Grow example ==========")
    print(f"world before:   {INITIAL_ACTIVE}")
    print(f"world after:    {WORLD_SIZE}")
    print(f"recovery:       {recovery_ms:.1f} ms")
    print(f"backend ops:    {[n for n, _ in backend.op_log]}")
    print(f"loss trajectory: before={losses_before[0]:.4f}->{losses_before[-1]:.4f}, "
          f"after={losses_after[0]:.4f}->{losses_after[-1]:.4f}")


if __name__ == "__main__":
    main()
