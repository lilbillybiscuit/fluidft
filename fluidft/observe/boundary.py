"""Boundary, Session, snapshot sigma, propagation algorithm (grammar §6, §6.1)."""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterator, Optional

if TYPE_CHECKING:
    from fluidft.observe.events import Event
    from fluidft.compute.policy import Policy
    from fluidft.compute.state import TrainingState

log = logging.getLogger("fluidft.boundary")


@dataclass
class Snapshot:
    """sigma — the captured state at boundary entry (grammar §6).

    Holds enough information to roll back the boundary's effects and resume
    from a known-good point. We capture: model state_dict reference, optimizer
    state reference, RNG state, data iterator position, step count.
    """

    step: int
    rng_state: object = None
    data_iter_pos: object = None
    # We deliberately do NOT clone weights here — that's expensive. The caller
    # provides a snapshot policy (e.g., async copy to host pinned memory).
    # For RL workloads where rollouts can be cheaply replayed, replay is enough.
    extra: dict = field(default_factory=dict)


@dataclass
class Boundary:
    """A boundary in the training program (grammar §6).

    A boundary defines:
      - what state is captured (snapshot)
      - what to do on event in this scope (propagation)
      - whether the planner can interrupt this scope or must wait for the next
        boundary
    """

    name: str
    propagation: str = "absorb"  # surface|absorb|split (see policy.py)
    snapshot: Optional[Snapshot] = None
    parent: Optional["Boundary"] = None


class _BoundaryStack:
    """Thread-local boundary stack. The Session is the root."""

    def __init__(self) -> None:
        self._local = threading.local()

    def stack(self) -> list[Boundary]:
        if not hasattr(self._local, "stack"):
            self._local.stack = []
        return self._local.stack

    def push(self, b: Boundary) -> None:
        self.stack().append(b)

    def pop(self) -> Boundary:
        return self.stack().pop()

    def current(self) -> Optional[Boundary]:
        s = self.stack()
        return s[-1] if s else None


_GLOBAL_STACK = _BoundaryStack()


class Session:
    """The training session: holds state, planner, detector, boundary stack.

    Used as a context manager; nested boundaries are created via `boundary()`.

    When a ``backend`` is supplied, ``Session`` drives the full fault-handling
    path: ``session.deliver(event)`` inside a boundary triggers the planner,
    calls ``backend.execute_transition(...)`` to issue the collective ops,
    and updates ``session.state`` to the post-transition logical state. User
    code reads ``backend.active_pg``, ``backend.active_ranks``, and
    ``backend.active_world`` after the boundary exits.

    When ``backend`` is None (the default), the session only updates its
    logical state; the user is responsible for issuing backend ops.
    """

    def __init__(
        self,
        state: "TrainingState",
        policy: "Policy | None" = None,
        *,
        backend=None,
        planner=None,
        detector=None,
    ) -> None:
        from fluidft.compute.planner import Planner
        from fluidft.compute.policy import Policy

        self.state = state
        self.policy = policy if policy is not None else Policy.default()
        self.backend = backend
        self.planner = planner if planner is not None else Planner(policy=self.policy)
        self.detector = detector
        self._step = 0
        self._pending_event: Optional["Event"] = None

    # -------------------------------------------------------------------------
    # Boundary management
    # -------------------------------------------------------------------------

    @contextmanager
    def boundary(
        self,
        name: str,
        *,
        propagation: str = "absorb",
        capture_rng: bool = True,
    ) -> Iterator[Boundary]:
        """Open a named boundary scope.

        On entry: captures snapshot sigma, pushes onto boundary stack.
        On exit (normal): pops, processes any pending event, resets snapshot.
        On exit (Event raised inside): catches, runs Propagate algorithm.
        """
        snap = Snapshot(step=self._step)
        if capture_rng:
            try:
                import torch

                snap.rng_state = torch.random.get_rng_state()
            except ImportError:
                pass
        b = Boundary(
            name=name,
            propagation=propagation,
            snapshot=snap,
            parent=_GLOBAL_STACK.current(),
        )
        _GLOBAL_STACK.push(b)
        try:
            yield b
        except _PropagatedEvent as pe:
            # Only handle if this is the chosen target; otherwise surface to
            # the parent boundary by re-raising so its `try/except` catches.
            if pe.target is b:
                self._handle_event_at_boundary(pe.event, b)
            else:
                raise
        finally:
            popped = _GLOBAL_STACK.pop()
            assert popped is b

    # -------------------------------------------------------------------------
    # Event delivery and propagation
    # -------------------------------------------------------------------------

    def deliver(self, event: "Event") -> None:
        """Deliver an event to the session.

        If we are inside a boundary, the event is propagated up to the
        innermost boundary whose policy is 'absorb' (or to the session root).
        Outside any boundary, it is handled immediately.
        """
        log.info(f"deliver: {event.__class__.__name__}")
        cur = _GLOBAL_STACK.current()
        if cur is None:
            self._handle_event_at_root(event)
            return
        # Walk up to find the innermost absorbing boundary.
        target = cur
        while target.parent is not None and target.propagation == "surface":
            target = target.parent
        # Raise inside the current boundary — the contextmanager catches it.
        # We attach the chosen target so the handler knows which boundary's
        # snapshot to roll back to.
        raise _PropagatedEvent(event=event, target=target)

    def report_loss(
        self,
        device=None,
        *,
        device_id: int | None = None,
        rank: int | None = None,
    ) -> None:
        """Report a lost device using the session's current logical state.

        ``rank`` is a convenience alias for the physical device id. This keeps
        training loops declarative at the fault boundary:

            with session.boundary("step"):
                ...
                session.report_loss(rank=failed_rank)
        """
        from fluidft.observe.events import Loss
        from fluidft.observe.planning import device_by_id

        supplied = sum(x is not None for x in (device, device_id, rank))
        if supplied != 1:
            raise ValueError("provide exactly one of device, device_id, or rank")
        if device is None:
            device = device_by_id(self.state, device_id if device_id is not None else rank)
        self.deliver(Loss(device=device))

    def _handle_event_at_root(self, event: "Event") -> None:
        plan = self.planner.plan(self.state, event)
        if plan is None:
            log.warning(f"no feasible plan for {event!r}; deferring")
            self._pending_event = event
            return
        log.info(f"applying plan: {plan.__class__.__name__} {plan!r}")
        # Apply (skeleton: actual realization in transitions/*).
        self.state = self._apply(plan)

    def _handle_event_at_boundary(self, event: "Event", boundary: Boundary) -> None:
        # Step 1: roll back to boundary snapshot (skeleton).
        if boundary.snapshot is not None and boundary.snapshot.rng_state is not None:
            try:
                import torch

                torch.random.set_rng_state(boundary.snapshot.rng_state)
            except ImportError:
                pass
        # Step 2: pick a transition.
        plan = self.planner.plan(self.state, event)
        if plan is None:
            log.error(f"no feasible plan for {event!r} at boundary {boundary.name}")
            raise event
        log.info(f"boundary {boundary.name}: applying {plan.__class__.__name__}")
        self.state = self._apply(plan)

    def _apply(self, plan) -> "TrainingState":
        """Realize a transition: compute the logical post-state, then ---
        if a backend is attached --- ask the backend to execute the plan's
        op sequence (quiesce, rebuild_groups, redistribute, ...).

        When ``self.backend is None``, this returns the new logical state
        and leaves side effects to the caller. When a backend is attached,
        the backend issues its framework-specific collectives and this
        method still returns the same logical state so the caller observes
        a fully-applied transition after ``session.deliver(event)`` returns.
        """
        pre_state = self.state
        result = plan.apply(pre_state)
        new_state = result.new_state if result.new_state is not None else pre_state
        if self.backend is not None:
            self.backend.execute_transition(plan, result, pre_state)
        return new_state

    # -------------------------------------------------------------------------

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # Tear down: flush pending event if any.
        if self._pending_event is not None:
            log.info("Session exit: flushing pending event")
            self._handle_event_at_root(self._pending_event)
            self._pending_event = None


class _PropagatedEvent(Exception):
    """Internal exception used to bubble events up to the right boundary."""

    def __init__(self, event: "Event", target: Boundary) -> None:
        super().__init__(f"event {event} propagated to {target.name}")
        self.event = event
        self.target = target


__all__ = ["Session", "Boundary", "Snapshot"]
