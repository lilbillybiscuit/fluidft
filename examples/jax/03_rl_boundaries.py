"""Nested recovery boundaries for RL-style training (JAX backend).

JAX-flavor mirror of ``../pytorch/03_rl_boundaries.py``. Same three-level
boundary pattern from the grammar's §7.2 RL Training Example:

  * Rollout boundary: tolerant to worker loss (retry the phase).
  * Reward boundary: stateless (retry the phase).
  * Training boundary: critical (in-memory recovery via DropUnit/Shrink).

Single-process CPU run; the pattern is the same regardless of device
count. This demo does not inject a real fault --- the point is the
boundary layout and the propagation semantics.

Run:
    python examples/jax/03_rl_boundaries.py
"""

from __future__ import annotations

import logging

import jax
import jax.numpy as jnp

import fluidft as flft
from fluidft.compute.axes import Replicated
from fluidft.backend.jax import JaxBackend, state_from_params

log = logging.getLogger("03_rl_boundaries")


HIDDEN = 32
N_EPOCHS = 3
N_ROLLOUTS_PER_EPOCH = 4
PPO_EPOCHS = 2
SEED = 1234


# ---- Toy policy (JAX / PyTree of arrays) ------------------------------
def init_policy(key: jax.Array) -> dict:
    k1, k2 = jax.random.split(key)
    return {
        "w1": jax.random.normal(k1, (HIDDEN, HIDDEN)) / jnp.sqrt(HIDDEN),
        "w2": jax.random.normal(k2, (HIDDEN, HIDDEN)) / jnp.sqrt(HIDDEN),
    }


def forward(params: dict, x: jax.Array) -> jax.Array:
    return jnp.maximum(x @ params["w1"], 0.0) @ params["w2"]


def policy_loss(params, x, rewards):
    preds = forward(params, x)
    return -(preds.mean(axis=-1) * rewards).mean()


@jax.jit
def ppo_step(params: dict, x: jax.Array, rewards: jax.Array, lr: float):
    val, grads = jax.value_and_grad(policy_loss)(params, x, rewards)
    new_params = jax.tree.map(lambda p, g: p - lr * g, params, grads)
    return new_params, val


# ---- Main --------------------------------------------------------------
def main():
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")

    key = jax.random.key(SEED)
    k_init, k_data = jax.random.split(key)
    params = init_policy(k_init)

    # Single-device typed mesh; the paradigm's boundary layout doesn't
    # depend on the device count, and this keeps the demo minimal.
    dev = jax.devices()[0]
    dt = dev.platform
    mesh = flft.init_typed_mesh(
        device_type=dt,
        mesh_shape=(1,),
        mesh_dim_names=("dp",),
        mesh_dim_types=(Replicated(),),
        devices=[flft.Device(id=0, type=dt, mem=16 * 1024**3,
                             flops=4e13, node_id=0)],
    )
    log.info(f"jax.devices[0]: {dev} ({dt})")
    state = state_from_params(params, mesh)
    assert flft.validate(state).ok

    backend = JaxBackend()
    session = flft.Session(state=state, policy=flft.Policy.default())

    log.info("Starting JAX RL training with nested boundaries")

    total_loss = 0.0
    lr = 3e-4

    for epoch in range(N_EPOCHS):
        rollouts: list[jax.Array] = []
        rewards: list[jax.Array] = []

        # ===== Rollout phase (tolerant; surface faults to outer) =====
        for r in range(N_ROLLOUTS_PER_EPOCH):
            with session.boundary(f"rollout.{epoch}.{r}", propagation="surface"):
                k = jax.random.fold_in(k_data, epoch * 1000 + r)
                x = jax.random.normal(k, (8, HIDDEN))
                rollouts.append(x)

        # ===== Reward phase (stateless; surface faults) =====
        for r, x in enumerate(rollouts):
            with session.boundary(f"reward.{epoch}.{r}", propagation="surface"):
                rewards.append((x ** 2).sum(axis=-1))

        # ===== Training phase (critical; absorb faults) =====
        with session.boundary(f"training.{epoch}", propagation="absorb"):
            for ppo_step_i in range(PPO_EPOCHS):
                with session.boundary(f"step.{epoch}.{ppo_step_i}",
                                      propagation="surface"):
                    for x, rew in zip(rollouts, rewards):
                        params, loss = ppo_step(params, x, rew, lr)
                        total_loss += float(loss)

        log.info(f"epoch {epoch} done")

    print("\n========== fluidft JAX RL-boundaries example ==========")
    print(f"completed {N_EPOCHS} epochs x {N_ROLLOUTS_PER_EPOCH} rollouts")
    print(f"total cumulative loss: {total_loss:.4f}")
    print(f"backend ops issued:   {[n for n, _ in backend.op_log] or '[none]'}")
    print("""
Same paradigm story as the PyTorch RL-boundaries demo. The boundary
layout (rollout surface / reward surface / training absorb) is framework
neutral --- only the backend changes.
""")


if __name__ == "__main__":
    main()
