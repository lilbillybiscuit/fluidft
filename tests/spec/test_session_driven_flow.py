"""
Conformance test for the closed Session/Backend contract.

Verifies that ``session.deliver(event)`` inside a ``session.boundary(...)``
scope:
  1. Routes to ``Session._handle_event_at_boundary``.
  2. Picks a transition via the planner.
  3. Calls ``backend.execute_transition`` with (transition, result, pre_state).
  4. Updates ``session.state`` to the post-transition logical state.

Uses the SimulationBackend so this test runs with zero framework deps
and no process groups. Real PyTorch and JAX backends exercise the same
path in the examples/ demos on actual GPUs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from fluidft.backend.sim import SimulationBackend
from fluidft.compute.axes import Replicated
from fluidft.compute.objects import Axis, Device, Layout, TensorMeta, TypedDeviceMesh
from fluidft.compute.state import OptimizerStateMeta, TrainingState, validate
from fluidft.compute.policy import Policy
from fluidft.observe.boundary import Session
from fluidft.observe.events import Loss


@dataclass
class _RecordingSimBackend(SimulationBackend):
    """Extends SimulationBackend to record every execute_transition call."""

    transitions_seen: list = field(default_factory=list)

    def execute_transition(self, transition, result, pre_state) -> None:
        self.transitions_seen.append({
            "type": type(transition).__name__,
            "pre_devices": [d.id for d in pre_state.devices],
            "post_devices": [d.id for d in (result.new_state or pre_state).devices],
        })


def _build_dp8_state() -> TrainingState:
    devices = [
        Device(id=i, type="cuda", mem=16 * 1024**3, flops=4e13, node_id=0)
        for i in range(8)
    ]
    mesh = TypedDeviceMesh(
        devices=list(devices),
        axes=[Axis(name="dp", size=8, type=Replicated())],
    )
    tensors = [
        TensorMeta(fqn=f"w{i}", shape=(128, 128), dtype="float32", role="parameter")
        for i in range(3)
    ]
    return TrainingState(
        devices=devices, mesh=mesh, tensors=tensors,
        layout=Layout(mesh=mesh, pi={}),
        optimizer_state={t.fqn: OptimizerStateMeta(fqn=t.fqn) for t in tensors},
    )


def test_session_deliver_routes_through_backend():
    """session.deliver(event) inside a boundary -> planner picks DropUnit ->
    backend.execute_transition is called with the transition + result + pre-state ->
    session.state becomes the post-transition state."""
    state = _build_dp8_state()
    assert validate(state).ok

    backend = _RecordingSimBackend()
    session = Session(state=state, policy=Policy.default(), backend=backend)

    pre_device_ids = [d.id for d in session.state.devices]
    assert pre_device_ids == list(range(8))

    # Deliver a Loss event from inside an absorbing boundary.
    with session.boundary("step", propagation="absorb"):
        session.deliver(Loss(device=session.state.devices[3]))
        # deliver raises _PropagatedEvent which the boundary catches on
        # exit; nothing after this line is reached.

    # After the boundary exits, the session reflects the transition.
    post_device_ids = [d.id for d in session.state.devices]
    assert len(post_device_ids) == 7
    assert 3 not in post_device_ids

    # The backend's execute_transition was called once with the right data.
    assert len(backend.transitions_seen) == 1
    seen = backend.transitions_seen[0]
    assert seen["type"] == "DropUnit"
    assert seen["pre_devices"] == list(range(8))
    assert 3 not in seen["post_devices"]


def test_session_without_backend_still_works():
    """Backward compat: Session with no backend still updates logical state."""
    state = _build_dp8_state()
    session = Session(state=state, policy=Policy.default(), backend=None)

    with session.boundary("step", propagation="absorb"):
        session.deliver(Loss(device=session.state.devices[5]))

    assert len(session.state.devices) == 7
    assert all(d.id != 5 for d in session.state.devices)


def test_session_defaults_policy_and_reports_rank_loss():
    """Syntax sugar: users can report a failed physical rank directly."""
    state = _build_dp8_state()
    session = Session(state=state)

    with session.boundary("step"):
        session.report_loss(rank=6)

    assert len(session.state.devices) == 7
    assert all(d.id != 6 for d in session.state.devices)


if __name__ == "__main__":
    test_session_deliver_routes_through_backend()
    test_session_without_backend_still_works()
    print("OK: Session-driven flow conformance")
