"""Declarative event-to-transition planning helpers.

This module is intentionally framework-neutral. It is the small API surface a
benchmark or runtime should call when it has observed a fault event and wants
FluidFT to decide what transition applies to the current logical state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, Sequence

from fluidft.compute.state import TrainingState, ValidityResult, validate
from fluidft.observe.events import Event, Loss, affected_axes

if TYPE_CHECKING:
    from fluidft.compute.policy import Policy
    from fluidft.compute.planner import Planner


@dataclass(frozen=True)
class TransitionDecision:
    """Planner output plus the logical state that would result from it."""

    event: Event
    affected: dict[str, int]
    transition: Any
    plan_ops: list[str]
    pre_validity: ValidityResult
    post_validity: ValidityResult
    result: Any

    @property
    def new_state(self) -> TrainingState:
        return self.result.new_state

    @property
    def transition_name(self) -> str:
        return type(self.transition).__name__

    def as_record(self) -> dict:
        """JSON-friendly summary for benchmark logs."""
        rec = {
            "event": type(self.event).__name__,
            "affected": dict(self.affected),
            "transition": self.transition_name,
            "plan_ops": list(self.plan_ops),
            "pre_valid": bool(self.pre_validity.ok),
            "post_valid": bool(self.post_validity.ok),
        }
        axis_name = getattr(self.transition, "axis_name", None)
        axis_position = getattr(self.transition, "axis_position", None)
        if axis_name is not None:
            rec["axis_name"] = axis_name
        if axis_position is not None:
            rec["axis_position"] = axis_position
        new_size = getattr(self.transition, "new_size", None)
        if new_size is not None:
            rec["new_size"] = new_size
        if self.new_state is not None:
            rec["new_mesh_shape"] = list(self.new_state.mesh.shape)
        return rec


def device_by_id(state: TrainingState, device_id: int):
    """Return the current mesh device with this physical id."""
    for d in state.mesh.devices:
        if d.id == device_id:
            return d
    raise KeyError(f"device id {device_id} is not active in the current mesh")


def loss_event_for_device_id(state: TrainingState, device_id: int) -> Loss:
    """Build a Loss event for a physical device id in the current mesh."""
    return Loss(device=device_by_id(state, device_id))


def plan_event(
    state: TrainingState,
    event: Event,
    *,
    policy: "Policy | None" = None,
    planner: "Planner | None" = None,
) -> TransitionDecision:
    """Plan and logically apply the transition for ``event``.

    Callers should use the returned transition and ``new_state`` as the source
    of truth for logical metadata. Physical execution remains the backend's
    responsibility.
    """
    if planner is None:
        from fluidft.compute.policy import Policy
        from fluidft.compute.planner import Planner

        planner = Planner(policy=policy or Policy.default())
    transition = planner.plan(state, event)
    if transition is None:
        raise RuntimeError(f"no feasible FluidFT transition for {event!r}")
    pre_validity = validate(state)
    result = transition.apply(state)
    new_state = result.new_state if result.new_state is not None else state
    post_validity = validate(new_state)
    if not post_validity.ok:
        raise RuntimeError(
            f"FluidFT transition {type(transition).__name__} produced an "
            f"invalid state: {post_validity.reason()}"
        )
    return TransitionDecision(
        event=event,
        affected=affected_axes(event, state.mesh),
        transition=transition,
        plan_ops=list(result.plan),
        pre_validity=pre_validity,
        post_validity=post_validity,
        result=result,
    )


def plan_loss_for_device_id(
    state: TrainingState,
    device_id: int,
    *,
    policy: "Policy | None" = None,
    planner: "Planner | None" = None,
) -> TransitionDecision:
    """Convenience wrapper for the common rank-loss case."""
    return plan_event(
        state,
        loss_event_for_device_id(state, device_id),
        policy=policy,
        planner=planner,
    )


def plan_losses(
    state: TrainingState,
    loss_device_ids: Sequence[int] | Iterable[int],
    *,
    policy: "Policy | None" = None,
    planner: "Planner | None" = None,
) -> tuple[TrainingState, list[TransitionDecision]]:
    """Plan and apply a sequence of `Loss` events for each device id.

    Args:
        state: Starting training state.
        loss_device_ids: Device ids in fault order.
        policy/planner: Optional overrides.

    Returns:
        A tuple `(final_state, decisions)` where each decision corresponds
        to one input device id and carries the transition+new state in sequence.
    """
    decisions: list[TransitionDecision] = []
    current_state = state
    for device_id in loss_device_ids:
        decision = plan_loss_for_device_id(
            current_state,
            device_id,
            policy=policy,
            planner=planner,
        )
        decisions.append(decision)
        current_state = decision.new_state
    return current_state, decisions
