"""Example: RL training loop with nested fluidft boundaries.

This is the canonical use-case from grammar §6 for boundary nesting:

  - "epoch":   surface (recovery should not bubble out of an entire epoch)
  - "rollout": surface (an in-flight rollout can be replayed; recovery is fine here)
  - "update":  absorb  (the policy update is the safe rollback point — losing a
                        DP unit mid-update means rolling back the optimizer step
                        and re-issuing it on the smaller mesh)

This example does not need a real GPU or PyTorch; it uses fluidft's
in-memory state machine to demonstrate the propagation algorithm.

Run with: `python examples/rl_boundaries.py`
"""

from __future__ import annotations

import logging

import fluidft as flft
from fluidft.compute.axes import Replicated
from fluidft.observe.events import Loss

logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")


def build_initial_state() -> flft.TrainingState:
    """A 4-way DP setup with one parameter -- the smallest interesting case."""
    devices = [
        flft.Device(id=i, type="cuda", mem=15 * 1024**3, flops=8.1e12, node_id=0)
        for i in range(4)
    ]
    mesh = flft.TypedDeviceMesh(
        devices=devices,
        axes=[flft.Axis(name="dp", size=4, type=Replicated())],
    )
    layout = flft.Layout(mesh=mesh, pi={})
    tensors = [flft.TensorMeta(
        fqn="policy.weight", shape=(2048, 2048), dtype="float32", role="parameter"
    )]
    state = flft.TrainingState(
        devices=devices,
        mesh=mesh,
        tensors=tensors,
        layout=layout,
        optimizer_state={},
    )
    state.optimizer_state = {
        t.fqn: flft.OptimizerStateMeta(fqn=t.fqn) for t in tensors
    }
    return state


def main() -> None:
    state = build_initial_state()
    print(f"initial: dp size = {state.mesh.axis('dp').size}, "
          f"devices = {[d.id for d in state.mesh.devices]}")

    session = flft.Session(state=state, policy=flft.Policy.default())

    # Epoch 0: 2 rollouts, then 1 policy update. We inject a Loss inside the
    # second rollout to demonstrate that it is absorbed by the *update*
    # boundary -- which means the rollout itself surfaces the event upward,
    # the update absorbs, and recovery happens before the policy update is
    # re-applied on the smaller mesh.
    with session.boundary("epoch", propagation="surface"):
        for rollout_idx in range(2):
            with session.boundary("rollout", propagation="surface"):
                print(f"  rollout {rollout_idx}: collecting trajectories...")
                # Simulate a fault inside rollout 1.
                if rollout_idx == 1:
                    failed = session.state.mesh.devices[2]
                    print(f"    !! rank {failed.id} failed during rollout")
                    # Wrap the deliver in a fresh "update" boundary that
                    # absorbs. In a real RL loop this would be the gradient-
                    # update step that follows the rollout.
                    with session.boundary("update", propagation="absorb"):
                        session.deliver(Loss(device=failed))
                    print(f"    after recovery: dp size = "
                          f"{session.state.mesh.axis('dp').size}, "
                          f"devices = {[d.id for d in session.state.mesh.devices]}")

    # Final state: validity holds, mesh shrunk by one.
    result = flft.validate(session.state)
    print(f"final: dp size = {session.state.mesh.axis('dp').size}, "
          f"validity = {result.reason()}")
    assert result.ok
    assert session.state.mesh.axis("dp").size == 3


if __name__ == "__main__":
    main()
