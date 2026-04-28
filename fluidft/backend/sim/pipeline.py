"""Simulation helpers for pipeline-parallel recovery.

The simulator deliberately models recovery control flow, not tensor math.  It
is used to validate the declarative contract: a PP rank failure aborts the
current pipeline window, rolls back to an optimizer-step boundary, applies a
logical transition, rebuilds the schedule, and replays at most one step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SimulatedRecovery:
    transition: str
    pre_epoch: int
    post_epoch: int
    lost_steps: int
    ops: tuple[str, ...]
    state: Any


@dataclass
class PipelineRecoverySimulator:
    """Pure-Python PP recovery simulator for planner and API tests."""

    state: Any
    planner: Any
    membership_epoch: int = 0
    step: int = 0
    in_flight_microbatches: int = 0
    log: list[dict[str, Any]] = field(default_factory=list)

    def begin_step(self, microbatches: int = 1) -> None:
        if self.in_flight_microbatches:
            raise RuntimeError("cannot begin a new step while microbatches are in flight")
        self.in_flight_microbatches = int(microbatches)
        self.log.append(
            {
                "kind": "step_started",
                "step": self.step,
                "microbatches": self.in_flight_microbatches,
                "epoch": self.membership_epoch,
            }
        )

    def finish_step(self) -> None:
        self.in_flight_microbatches = 0
        self.step += 1
        self.log.append(
            {
                "kind": "step_committed",
                "step": self.step,
                "epoch": self.membership_epoch,
            }
        )

    def fail_device(self, device_id: int) -> SimulatedRecovery:
        from fluidft.observe.planning import loss_event_for_device_id

        event = loss_event_for_device_id(self.state, device_id)
        plan = self.planner.plan(self.state, event)
        if plan is None:
            raise RuntimeError(f"no recovery plan for device {device_id}")

        pre_epoch = self.membership_epoch
        lost_steps = 1 if self.in_flight_microbatches else 0
        if self.in_flight_microbatches:
            self.log.append(
                {
                    "kind": "pipeline_window_aborted",
                    "step": self.step,
                    "microbatches": self.in_flight_microbatches,
                    "epoch": self.membership_epoch,
                }
            )
            self.in_flight_microbatches = 0

        result = plan.apply(self.state)
        self.state = result.new_state if result.new_state is not None else self.state
        self.membership_epoch += 1
        ops = tuple(result.plan)

        self.log.append(
            {
                "kind": "transition_committed",
                "transition": type(plan).__name__,
                "ops": list(ops),
                "pre_epoch": pre_epoch,
                "post_epoch": self.membership_epoch,
                "lost_steps": lost_steps,
            }
        )
        if any(op == "ReplayStep" for op in ops):
            self.log.append(
                {
                    "kind": "step_replay_required",
                    "step": self.step,
                    "epoch": self.membership_epoch,
                }
            )
        return SimulatedRecovery(
            transition=type(plan).__name__,
            pre_epoch=pre_epoch,
            post_epoch=self.membership_epoch,
            lost_steps=lost_steps,
            ops=ops,
            state=self.state,
        )


__all__ = ["PipelineRecoverySimulator", "SimulatedRecovery"]
