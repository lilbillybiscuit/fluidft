"""JAX proof-of-concept: DP=8 training with a mid-training DropUnit.

Demonstrates that the Transition Calculus admits a second framework (JAX)
without any change to the framework-neutral specification (Layers 1-3).
Trains a tiny MLP under pjit on a Replicated DP=8 mesh across 8 GPUs,
kills a device at step ``KILL_STEP``, and continues training on the
surviving DP=7 mesh.

What this example establishes:
  * ``fluidft.compute`` works unchanged (no torch in the import path).
  * ``fluidft.observe`` events (Loss, Planner) fire the same way as they
    do under PyTorch.
  * ``fluidft.backend.jax.JaxBackend`` implements the Backend ABC.
  * Same ``Planner`` + ``Policy`` + ``Loss`` event produce a DropUnit plan
    that the JAX backend executes via ``jax.sharding.Mesh`` rebuild.

Run:
    python examples/jax/01_dp_drop.py

Requires 8 JAX devices. On a CPU-only box you can smoke-test by setting
``XLA_FLAGS="--xla_force_host_platform_device_count=8"`` before invoking.
"""

from __future__ import annotations

import argparse
import logging
import time

import numpy as np

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec

# Framework-neutral specification (no torch, no jax)
import fluidft as flft
from fluidft.compute.axes import Replicated
from fluidft.observe.events import Loss

# JAX backend
from fluidft.backend.jax import JaxBackend, state_from_params


log = logging.getLogger("jax_dp_drop")


WORLD_SIZE = 8
RANK_TO_DROP = 3
N_BEFORE = 10
N_AFTER = 10
HIDDEN = 128
SEED = 1234


# ---------------------------------------------------------------------------
# Tiny pure-JAX MLP step
# ---------------------------------------------------------------------------


def _init_params(key: jax.Array, hidden: int) -> dict:
    k1, k2, k3 = jax.random.split(key, 3)
    return {
        "w1": jax.random.normal(k1, (hidden, hidden)) / jnp.sqrt(hidden),
        "w2": jax.random.normal(k2, (hidden, hidden)) / jnp.sqrt(hidden),
        "w3": jax.random.normal(k3, (hidden, hidden)) / jnp.sqrt(hidden),
    }


def _forward(params: dict, x: jax.Array) -> jax.Array:
    h = jnp.maximum(x @ params["w1"], 0.0)
    h = jnp.maximum(h @ params["w2"], 0.0)
    return h @ params["w3"]


def _loss_fn(params: dict, x: jax.Array, y: jax.Array) -> jax.Array:
    pred = _forward(params, x)
    return jnp.mean((pred - y) ** 2)


def _make_step(mesh: Mesh):
    """Create a jit'd training step for the given mesh. Called again after
    the mesh changes (DropUnit rebuilds the mesh and recompiles the step)."""
    in_sharding = NamedSharding(mesh, PartitionSpec("dp"))
    param_sharding = NamedSharding(mesh, PartitionSpec())  # Replicate

    @jax.jit
    def step(params, x, y, lr):
        def loss(p):
            return _loss_fn(p, x, y)
        loss_val, grads = jax.value_and_grad(loss)(params)
        new_params = jax.tree.map(lambda p, g: p - lr * g, params, grads)
        return new_params, loss_val

    return step, in_sharding, param_sharding


# ---------------------------------------------------------------------------
# fluidft mesh construction (framework-neutral)
# ---------------------------------------------------------------------------


def _build_typed_mesh(world_size: int, device_type: str):
    """Build a TypedDeviceMesh --- the only bit the user has to spell out
    explicitly. Tensors are extracted automatically from the model params
    via ``state_from_params`` below; no hand-built TensorMeta lists."""
    devices = [
        flft.Device(id=i, type=device_type, mem=16 * 1024**3, flops=4e13, node_id=0)
        for i in range(world_size)
    ]
    return flft.init_typed_mesh(
        device_type=device_type,
        mesh_shape=(world_size,),
        mesh_dim_names=("dp",),
        mesh_dim_types=(Replicated(),),
        devices=devices,
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="[%(name)s] %(message)s")

    devices = jax.devices()
    if len(devices) < WORLD_SIZE:
        raise SystemExit(
            f"This example needs {WORLD_SIZE} devices but JAX sees {len(devices)}."
        )
    devices = devices[:WORLD_SIZE]
    mesh = Mesh(np.array(devices, dtype=object).reshape((WORLD_SIZE,)), ("dp",))
    device_type = devices[0].platform
    log.info(f"starting mesh: {mesh} with {len(devices)} {device_type} devices")

    # JAX backend + initial model/params.
    backend = JaxBackend()
    key = jax.random.key(SEED)
    k_init, k_data = jax.random.split(key)
    params = _init_params(k_init, HIDDEN)
    step_fn, in_sharding, param_sharding = _make_step(mesh)
    params = jax.device_put(params, param_sharding)
    backend.bind_mesh(mesh, params)

    # fluidft: derive the framework-neutral training state from the params
    # pytree. The helper walks the tree, extracts (fqn, shape, dtype) per
    # leaf, and fills in OptimizerStateMeta so C4 passes by default. No
    # hand-built TensorMeta lists.
    typed_mesh = _build_typed_mesh(WORLD_SIZE, device_type)
    state = state_from_params(params, typed_mesh)
    assert flft.validate(state).ok, "initial state failed validity check"
    log.info(f"derived state with {len(state.tensors)} parameters from params pytree")

    # Synthetic batch. We reshard the input to DP across the mesh.
    x = jax.random.normal(k_data, (WORLD_SIZE * 4, HIDDEN))
    y = jax.random.normal(jax.random.fold_in(k_data, 1), (WORLD_SIZE * 4, HIDDEN))
    x = jax.device_put(x, in_sharding)
    y = jax.device_put(y, in_sharding)
    lr = 1e-2

    losses_before: list[float] = []
    losses_after: list[float] = []

    # --- Phase 1: train ---
    for step in range(N_BEFORE):
        params, loss = step_fn(params, x, y, lr)
        losses_before.append(float(loss))
    log.info(f"before kill: loss {losses_before[0]:.4f} -> {losses_before[-1]:.4f}")

    # --- Phase 2: inject fault, plan, execute ---
    planner = flft.Planner(policy=flft.Policy.default())
    failed_device = state.devices[RANK_TO_DROP]
    event = Loss(device=failed_device)

    t0 = time.perf_counter()
    plan = planner.plan(state, event)
    assert plan is not None, "planner produced no plan"
    assert isinstance(plan, flft.DropUnit), f"expected DropUnit, got {type(plan).__name__}"
    log.info(f"planner chose {type(plan).__name__} for {event}")

    # Execute the plan on the JAX backend.
    backend.quiesce()
    survivors = [d.id for d in state.devices if d.id != failed_device.id]
    backend.rebuild_groups({
        "survivors": survivors,
        "axis_name": "dp",
        "axis_size": len(survivors),
    })

    # Apply the transition to the fluidft training state.
    result = plan.apply(state)
    state = result.new_state
    assert flft.validate(state).ok, "post-transition state is invalid"
    recovery_s = time.perf_counter() - t0
    log.info(f"recovery took {recovery_s*1000:.1f} ms")

    # --- Phase 3: rebuild pjit artifacts on the new mesh and keep training ---
    new_mesh = backend.mesh
    step_fn, in_sharding, param_sharding = _make_step(new_mesh)

    # For a Replicated axis, params on survivors are already complete copies;
    # we just re-place them on the new (smaller) mesh.
    params = jax.device_put(params, param_sharding)

    # Re-shape inputs for the new DP size.
    new_world = len(survivors)
    x = jax.random.normal(jax.random.fold_in(k_data, 2), (new_world * 4, HIDDEN))
    y = jax.random.normal(jax.random.fold_in(k_data, 3), (new_world * 4, HIDDEN))
    x = jax.device_put(x, in_sharding)
    y = jax.device_put(y, in_sharding)

    for step in range(N_AFTER):
        params, loss = step_fn(params, x, y, lr)
        losses_after.append(float(loss))
    log.info(f"after recovery: loss {losses_after[0]:.4f} -> {losses_after[-1]:.4f}")

    # --- Checks ---
    assert state.mesh.axes[0].size == new_world
    assert not any(l != l for l in losses_before + losses_after)  # no NaN
    assert losses_after[-1] < losses_before[0], "loss should have decreased overall"

    print("\n========== fluidft JAX DP-only DropUnit example ==========")
    print(f"world before:    {WORLD_SIZE}")
    print(f"world after:     {new_world}")
    print(f"recovery wall-clock: {recovery_s*1000:.1f} ms")
    print(f"loss before kill: {losses_before[0]:.4f} -> {losses_before[-1]:.4f}")
    print(f"loss after recovery: {losses_after[0]:.4f} -> {losses_after[-1]:.4f}")
    print(f"backend op log: {[name for name, _ in backend.op_log]}")
    print("\nAll assertions passed.")


if __name__ == "__main__":
    main()
