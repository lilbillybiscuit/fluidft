"""Unit tests for fluidft.Session and fluidft.Boundary.

Covers:
  - basic context manager: enter / exit / boundary stack push & pop
  - snapshot capture (step counter)
  - event delivery without a boundary -> handled at root
  - event delivery inside an absorbing boundary -> handled at that boundary
  - nested boundaries with surface propagation -> handled at the outer
  - nested boundaries with absorb propagation -> handled at the inner
  - state mutation: after handling, session.state reflects the transition's apply()
"""

from __future__ import annotations

import pytest

import fluidft as flft
from fluidft.compute.axes import Replicated
from fluidft.observe.boundary import _GLOBAL_STACK
from fluidft.observe.events import Loss

from _state_helpers import make_state, small_param


@pytest.fixture
def dp4_state():
    return make_state(
        mesh_shape=(4,),
        mesh_dim_names=("dp",),
        mesh_dim_types=(Replicated(),),
        tensors=[small_param("layer.weight", shape=(2048, 2048))],
    )


@pytest.fixture
def session(dp4_state):
    return flft.Session(state=dp4_state, policy=flft.Policy.default())


@pytest.fixture(autouse=True)
def _reset_stack():
    """Ensure the (process-global, thread-local) boundary stack is empty
    between tests so a leak from one test does not break the next.
    """
    yield
    while _GLOBAL_STACK.current() is not None:
        _GLOBAL_STACK.pop()


# ----------------------------------------------------------------------------
# Stack semantics
# ----------------------------------------------------------------------------


class TestBoundaryStack:
    def test_no_boundary_after_exit(self, session):
        with session.boundary("step"):
            assert _GLOBAL_STACK.current() is not None
            assert _GLOBAL_STACK.current().name == "step"
        assert _GLOBAL_STACK.current() is None

    def test_nested_push_pop(self, session):
        with session.boundary("outer"):
            assert _GLOBAL_STACK.current().name == "outer"
            with session.boundary("inner"):
                assert _GLOBAL_STACK.current().name == "inner"
                assert _GLOBAL_STACK.current().parent.name == "outer"
            # After inner pop, outer is current again.
            assert _GLOBAL_STACK.current().name == "outer"
        assert _GLOBAL_STACK.current() is None

    def test_snapshot_captures_step(self, session):
        session._step = 42
        with session.boundary("step") as b:
            assert b.snapshot is not None
            assert b.snapshot.step == 42


# ----------------------------------------------------------------------------
# Event delivery
# ----------------------------------------------------------------------------


class TestEventDeliveryAtRoot:
    def test_loss_outside_boundary_handled_immediately(self, session):
        # Lose device 2 (a Replicated unit). Planner picks DropUnit / Shrink.
        failed = session.state.mesh.devices[2]
        session.deliver(Loss(device=failed))
        # State has been mutated: mesh axis size dropped from 4 to 3.
        assert session.state.mesh.axis("dp").size == 3
        assert all(d.id != failed.id for d in session.state.mesh.devices)


class TestEventDeliveryInBoundary:
    def test_absorb_handles_at_boundary(self, session):
        original_size = session.state.mesh.axis("dp").size
        failed = session.state.mesh.devices[1]
        with session.boundary("step", propagation="absorb"):
            session.deliver(Loss(device=failed))
        assert session.state.mesh.axis("dp").size == original_size - 1

    def test_nested_surface_then_absorb_handles_at_outer(self, session):
        """Inner=surface, outer=absorb. Event must be handled at the outer."""
        failed = session.state.mesh.devices[2]
        outer_handled = []

        with session.boundary("outer", propagation="absorb"):
            with session.boundary("inner", propagation="surface"):
                # Patch the session's per-boundary handler to record which
                # boundary received the event.
                orig = session._handle_event_at_boundary

                def trace(event, boundary):
                    outer_handled.append(boundary.name)
                    return orig(event, boundary)

                session._handle_event_at_boundary = trace
                session.deliver(Loss(device=failed))
        assert outer_handled == ["outer"]
        assert session.state.mesh.axis("dp").size == 3

    def test_nested_absorb_handles_at_inner(self, session):
        """Both layers absorb. Event must stay at the inner one."""
        failed = session.state.mesh.devices[3]
        inner_handled = []

        with session.boundary("outer", propagation="absorb"):
            with session.boundary("inner", propagation="absorb"):
                orig = session._handle_event_at_boundary

                def trace(event, boundary):
                    inner_handled.append(boundary.name)
                    return orig(event, boundary)

                session._handle_event_at_boundary = trace
                session.deliver(Loss(device=failed))
        assert inner_handled == ["inner"]
        assert session.state.mesh.axis("dp").size == 3


class TestStateMutationViaApply:
    def test_drop_unit_through_session_passes_validity(self, session):
        failed = session.state.mesh.devices[0]
        session.deliver(Loss(device=failed))
        assert flft.validate(session.state).ok
