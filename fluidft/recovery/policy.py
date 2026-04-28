"""User-facing recovery policy for the Fluid recovery-layout compiler."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping, Sequence


PreserveMode = Literal["exact", "replayable", "recompute"]
RecoveryAction = Literal[
    "swap",
    "reshard",
    "drop_replica",
    "drop_structural_unit",
    "rebalance",
    "repartition_stage",
    "restore_checkpoint",
    "checkpoint",
]


@dataclass(frozen=True)
class Preservation:
    name: str
    mode: PreserveMode = "exact"


def Exact(name: str) -> Preservation:
    return Preservation(name=name, mode="exact")


def Replayable(name: str) -> Preservation:
    return Preservation(name=name, mode="replayable")


def Recompute(name: str) -> Preservation:
    return Preservation(name=name, mode="recompute")


@dataclass(frozen=True)
class RecoveryObjective:
    """Weighted recovery objective.

    The weights intentionally use high-level terms rather than backend timings.
    Concrete solvers can estimate each term from topology, state size, and
    backend capability metadata.
    """

    rollback: float = 100.0
    lost_capacity: float = 20.0
    recovery_time: float = 1.0
    steady_state_slowdown: float = 10.0
    data_movement: float = 1.0
    heterogeneity: float = 5.0
    risk: float = 1.0

    def score(self, terms: Mapping[str, float]) -> float:
        return (
            self.rollback * float(terms.get("rollback", 0.0))
            + self.lost_capacity * float(terms.get("lost_capacity", 0.0))
            + self.recovery_time * float(terms.get("recovery_time", 0.0))
            + self.steady_state_slowdown * float(terms.get("steady_state_slowdown", 0.0))
            + self.data_movement * float(terms.get("data_movement", 0.0))
            + self.heterogeneity * float(terms.get("heterogeneity", 0.0))
            + self.risk * float(terms.get("risk", 0.0))
        )


@dataclass(frozen=True)
class RecoveryPolicy:
    preserve: tuple[Preservation, ...] = (
        Preservation("params", "exact"),
        Preservation("optimizer", "exact"),
        Preservation("scheduler", "exact"),
        Preservation("rng", "replayable"),
        Preservation("sampler", "replayable"),
    )
    allow: tuple[RecoveryAction | str, ...] = (
        "swap",
        "drop_replica",
        "repartition_stage",
        "rebalance",
        "restore_checkpoint",
    )
    tolerate: Mapping[str, object] = field(default_factory=lambda: {"gpu_loss": 1})
    min_replicas: int = 1
    objective: RecoveryObjective = field(default_factory=RecoveryObjective)
    fallback: str = "latest_committed_checkpoint"
    prefer_live: bool = True
    metadata: Mapping[str, object] = field(default_factory=dict)

    def allows(self, action: str) -> bool:
        aliases = {
            "checkpoint": "restore_checkpoint",
            "drop_structural_unit": "drop_replica",
        }
        normalized = aliases.get(action, action)
        allowed = {aliases.get(str(a), str(a)) for a in self.allow}
        return normalized in allowed


def recovery(
    *,
    preserve: Sequence[Preservation | str] | None = None,
    allow: Sequence[RecoveryAction | str] | None = None,
    tolerate: Mapping[str, object] | None = None,
    objective: RecoveryObjective | None = None,
    min_replicas: int = 1,
    fallback: str = "latest_committed_checkpoint",
    prefer_live: bool = True,
    **metadata: object,
) -> RecoveryPolicy:
    normalized_preserve: tuple[Preservation, ...]
    if preserve is None:
        normalized_preserve = RecoveryPolicy().preserve
    else:
        normalized_preserve = tuple(
            item if isinstance(item, Preservation) else Preservation(str(item), "exact")
            for item in preserve
        )
    return RecoveryPolicy(
        preserve=normalized_preserve,
        allow=tuple(allow) if allow is not None else RecoveryPolicy().allow,
        tolerate=dict(tolerate or {"gpu_loss": 1}),
        min_replicas=min_replicas,
        objective=objective or RecoveryObjective(),
        fallback=fallback,
        prefer_live=prefer_live,
        metadata=metadata,
    )


def Minimize(**weights: float) -> RecoveryObjective:
    base = RecoveryObjective()
    return RecoveryObjective(
        rollback=float(weights.get("rollback", base.rollback)),
        lost_capacity=float(weights.get("lost_capacity", base.lost_capacity)),
        recovery_time=float(weights.get("recovery_time", base.recovery_time)),
        steady_state_slowdown=float(
            weights.get("steady_state_slowdown", weights.get("slowdown", base.steady_state_slowdown))
        ),
        data_movement=float(weights.get("data_movement", base.data_movement)),
        heterogeneity=float(weights.get("heterogeneity", base.heterogeneity)),
        risk=float(weights.get("risk", base.risk)),
    )


__all__ = [
    "Exact",
    "Minimize",
    "Preservation",
    "PreserveMode",
    "RecoveryAction",
    "RecoveryObjective",
    "RecoveryPolicy",
    "Recompute",
    "Replayable",
    "recovery",
]
