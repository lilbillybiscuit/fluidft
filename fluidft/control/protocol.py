"""Typed control-plane records for FluidFT external recovery."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from typing import Any


class ControlEventKind(str, Enum):
    FAULT_INTENT = "fault_intent"
    FAULT_INJECTED = "fault_injected"
    SIDECAR_COMMAND = "sidecar_command"
    TRAINER_KILLED = "trainer_killed"
    FAILURE_OBSERVED = "failure_observed"
    RECOVERY_REQUESTED = "recovery_requested"
    RECOVERY_PROPOSAL = "recovery_proposal"
    RECOVERY_PROPOSAL_REJECTED = "recovery_proposal_rejected"
    TRANSITION_COMMITTED = "transition_committed"
    TRANSITION_APPLIED = "transition_applied"
    RUN_ABORTED = "run_aborted"


@dataclass(frozen=True)
class FaultIntent:
    rank: int
    signal: str = "SIGKILL"
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FailureObservation:
    failed_rank: int
    failure_id: str
    pre_membership_epoch: int
    lease_id: str | None = None
    signal: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RecoveryProposal:
    failed_rank: int
    transition: str
    pre_membership_epoch: int
    survivor_ranks: tuple[int, ...]
    proposer_rank: int
    failure_id: str | None = None
    transition_id: str | None = None
    plan: dict[str, Any] = field(default_factory=dict)
    runtime_steps: tuple[str, ...] = ()


def jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {k: jsonable(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def event_record(kind: ControlEventKind | str, **payload: Any) -> dict[str, Any]:
    return {"kind": jsonable(kind), **jsonable(payload)}


__all__ = [
    "ControlEventKind",
    "FailureObservation",
    "FaultIntent",
    "RecoveryProposal",
    "event_record",
    "jsonable",
]
