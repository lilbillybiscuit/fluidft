"""Transition IR emitted by the recovery-layout compiler."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

from fluidft.compute.state import TrainingState


PlanPhase = Literal["prepare", "stage", "commit", "abort"]


@dataclass(frozen=True)
class TransitionIROp:
    phase: PlanPhase
    op: str
    args: Mapping[str, Any] = field(default_factory=dict)

    def as_record(self) -> dict[str, Any]:
        return {"phase": self.phase, "op": self.op, "args": dict(self.args)}


@dataclass(frozen=True)
class CostEstimate:
    terms: Mapping[str, float]
    score: float


@dataclass(frozen=True)
class MigrationPlan:
    candidate_id: str
    action: str
    realization: str
    target_state: TrainingState
    ops: tuple[TransitionIROp, ...]
    cost: CostEstimate
    rollback_boundary: str = "optimizer_step"
    lost_steps: int = 1
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def as_record(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "action": self.action,
            "realization": self.realization,
            "ops": [op.as_record() for op in self.ops],
            "cost": {"score": self.cost.score, "terms": dict(self.cost.terms)},
            "rollback_boundary": self.rollback_boundary,
            "lost_steps": self.lost_steps,
            "target_mesh_shape": list(self.target_state.mesh.shape),
            "metadata": dict(self.metadata),
        }


def ops_from_plan_strings(strings: list[str] | tuple[str, ...]) -> tuple[TransitionIROp, ...]:
    ops: list[TransitionIROp] = []
    for item in strings:
        if item.startswith(("Rollback", "Abort", "Quiesce")):
            phase: PlanPhase = "prepare"
        elif item.startswith(("Restore", "Redistribute", "Migrate", "Broadcast", "Load", "Save")):
            phase = "stage"
        elif item.startswith(("Rebuild", "Commit", "Replay")):
            phase = "commit"
        else:
            phase = "stage"
        ops.append(TransitionIROp(phase=phase, op=item))
    return tuple(ops)


__all__ = ["CostEstimate", "MigrationPlan", "PlanPhase", "TransitionIROp", "ops_from_plan_strings"]
