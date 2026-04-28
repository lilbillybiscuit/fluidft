"""Nested recovery boundaries for RL-style training (PyTorch backend).

The grammar's §7.2 ``RL Training Example`` in code. Different phases of a
PPO-like training loop have very different fault tolerance characteristics:

  * Rollout phase is tolerant: if a worker dies, retry the phase
    (the policy weights are unchanged, so regenerating trajectories is cheap).
  * Reward phase is stateless: retry the phase.
  * Training phase is critical: model state is at risk; a DropUnit or
    Shrink must be applied to preserve in-memory state.

The four-layer calculus expresses this as nested ``session.boundary()``
scopes. Each boundary carries its own policy; events bubble innermost
first until an absorbing policy handles them.

This demo runs a toy PPO loop (one policy network, synthetic rollouts
and rewards) with three nested boundaries and no real fault injection
--- the point is to show the pattern and the propagation semantics.

Run:
    python examples/pytorch/03_rl_boundaries.py

Single-process CPU run; no multi-GPU distribution is required for this
demo because the interesting mechanic is the boundary stack.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

import fluidft as flft
from fluidft.compute.axes import Replicated
from fluidft.backend.torch import PyTorchBackend, state_from_module

log = logging.getLogger("03_rl_boundaries")


HIDDEN = 64
N_EPOCHS = 3
N_ROLLOUTS_PER_EPOCH = 4
PPO_EPOCHS = 2
SEED = 1234


class TinyPolicy(nn.Module):
    def __init__(self, hidden: int = HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),
        )

    def forward(self, x):
        return self.net(x)


def generate_trajectories(policy: nn.Module, n: int = 4) -> torch.Tensor:
    """Pretend rollout: random inputs, run forward, return outputs."""
    with torch.no_grad():
        x = torch.randn(n, HIDDEN)
        return policy(x)


def score_trajectories(traj: torch.Tensor) -> torch.Tensor:
    """Pretend reward: sum of squares."""
    return (traj ** 2).sum(dim=-1)


def ppo_update(policy: nn.Module, traj: torch.Tensor, rewards: torch.Tensor,
               opt: torch.optim.Optimizer) -> float:
    """One PPO-style gradient step, pretending the trajectory is actions."""
    opt.zero_grad(set_to_none=True)
    preds = policy(torch.randn(traj.shape[0], HIDDEN))
    # Standard REINFORCE-ish toy loss.
    loss = -(preds.mean(dim=-1) * rewards).mean()
    loss.backward()
    opt.step()
    return float(loss.item())


def main():
    logging.basicConfig(level=logging.INFO,
                        format="[%(name)s] %(message)s")

    torch.manual_seed(SEED)
    policy = TinyPolicy()
    opt = torch.optim.AdamW(policy.parameters(), lr=3e-4)

    # Build a fluidft state. Single-device "mesh" for this demo.
    mesh = flft.init_typed_mesh(
        device_type="cpu",
        mesh_shape=(1,),
        mesh_dim_names=("dp",),
        mesh_dim_types=(Replicated(),),
        devices=[flft.Device(id=0, type="cpu", mem=8 * 1024**3,
                             flops=1e11, node_id=0)],
    )
    state = state_from_module(policy, mesh, optimizer=opt)

    # Different boundary scopes get different propagation policies.
    # The Session defaults are fine for this demo; a real RL trainer
    # would configure per-phase policies.
    backend = PyTorchBackend()
    session = flft.Session(state=state, policy=flft.Policy.default())

    log.info("Starting RL training with nested boundaries")

    total_loss = 0.0
    for epoch in range(N_EPOCHS):
        epoch_rollouts: list[torch.Tensor] = []
        epoch_rewards: list[torch.Tensor] = []

        # ============== Rollout phase (tolerant) ==============
        # If a rollout worker dies, we can retry this phase: the policy
        # is unchanged so replaying the rollouts produces a valid
        # (if slightly different) trajectory distribution.
        # "surface" propagation: faults surface to the outer boundary.
        for r in range(N_ROLLOUTS_PER_EPOCH):
            with session.boundary(f"rollout.{epoch}.{r}", propagation="surface"):
                traj = generate_trajectories(policy)
                epoch_rollouts.append(traj)

        # ============== Reward phase (stateless) ==============
        # Scoring has no model state; retrying is cheap.
        for r, traj in enumerate(epoch_rollouts):
            with session.boundary(f"reward.{epoch}.{r}", propagation="surface"):
                rewards = score_trajectories(traj)
                epoch_rewards.append(rewards)

        # ============== Training phase (critical) ==============
        # The outermost "training" boundary absorbs any fault that bubbles
        # up: DropUnit on a Replicated DP axis, Shrink on a Sharded axis,
        # Bypass/Rebalance on a Degrade event. Inner "step" boundaries
        # give fine-grained rollback points.
        with session.boundary(f"training.{epoch}", propagation="absorb"):
            for ppo_step in range(PPO_EPOCHS):
                with session.boundary(f"step.{epoch}.{ppo_step}",
                                      propagation="surface"):
                    for traj, rewards in zip(epoch_rollouts, epoch_rewards):
                        loss = ppo_update(policy, traj, rewards, opt)
                        total_loss += loss

        log.info(f"epoch {epoch} done")

    print("\n========== fluidft RL-boundaries example ==========")
    print(f"completed {N_EPOCHS} epochs x {N_ROLLOUTS_PER_EPOCH} rollouts")
    print(f"total cumulative loss: {total_loss:.4f}")
    print(f"backend ops issued:   {[n for n, _ in backend.op_log] or '[none]'}")
    print("""
The important thing is not that this demo recovered from anything
(it didn't) --- it is that the same code, with the same boundary
layout, would have recovered differently at each scope: rollouts
retry, rewards retry, training uses DropUnit or Shrink. Compare
with the grammar's §7.2 RL Training Example.
""")


if __name__ == "__main__":
    main()
