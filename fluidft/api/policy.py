"""User-facing FluidFT policy model."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class PreservationMode(str, Enum):
    EXACT = "exact"
    REPLAYABLE = "replayable"
    RECOMPUTE = "recompute"
    DISCARD = "discard"


class RepairKind(str, Enum):
    REBALANCE_WORK = "rebalance_work"
    BYPASS_UNIT = "bypass_unit"
    DROP_STRUCTURAL_UNIT = "drop_structural_unit"
    SWAP_SPARE = "swap_spare"
    ADMIT_UNIT = "admit_unit"
    RESHARD = "reshard"
    RESTORE_CHECKPOINT = "restore_checkpoint"
    RETRY_BOUNDARY = "retry_boundary"


class AdmissionMode(str, Enum):
    ANY = "any"
    BUNDLE = "bundle"
    MATCH_TYPE = "match_type"
    HOLD_AS_SPARE = "hold_as_spare"


class PropagationMode(str, Enum):
    LOCAL = "local"
    SCOPED = "scoped"
    COHORT = "cohort"


@dataclass(frozen=True)
class Preservation:
    name: str
    mode: PreservationMode = PreservationMode.EXACT


def Exact(name: str) -> Preservation:
    return Preservation(name, PreservationMode.EXACT)


def Replayable(name: str) -> Preservation:
    return Preservation(name, PreservationMode.REPLAYABLE)


def Recompute(name: str) -> Preservation:
    return Preservation(name, PreservationMode.RECOMPUTE)


@dataclass(frozen=True)
class ObjectiveWeights:
    rollback: float = 100.0
    lost_capacity: float = 20.0
    steady_state_slowdown: float = 10.0
    recovery_time: float = 1.0
    heterogeneity: float = 5.0
    data_movement: float = 0.1
    risk: float = 1.0

    def score(self, terms: dict[str, float]) -> float:
        return (
            self.rollback * float(terms.get("rollback", 0.0))
            + self.lost_capacity * float(terms.get("lost_capacity", 0.0))
            + self.steady_state_slowdown * float(terms.get("steady_state_slowdown", 0.0))
            + self.recovery_time * float(terms.get("recovery_time", 0.0))
            + self.heterogeneity * float(terms.get("heterogeneity", 0.0))
            + self.data_movement * float(terms.get("data_movement", 0.0))
            + self.risk * float(terms.get("risk", 0.0))
        )


def Minimize(**weights: float) -> ObjectiveWeights:
    base = ObjectiveWeights()
    return ObjectiveWeights(
        rollback=float(weights.get("rollback", base.rollback)),
        lost_capacity=float(weights.get("lost_capacity", base.lost_capacity)),
        steady_state_slowdown=float(
            weights.get("steady_state_slowdown", weights.get("slowdown", base.steady_state_slowdown))
        ),
        recovery_time=float(weights.get("recovery_time", base.recovery_time)),
        heterogeneity=float(weights.get("heterogeneity", base.heterogeneity)),
        data_movement=float(weights.get("data_movement", base.data_movement)),
        risk=float(weights.get("risk", base.risk)),
    )


@dataclass(frozen=True)
class AdmissionPolicy:
    mode: AdmissionMode = AdmissionMode.ANY
    unit: str | None = None
    bundle_size: int | None = None


def BundleAdmission(unit: str = "replica", bundle_size: int | None = None) -> AdmissionPolicy:
    return AdmissionPolicy(AdmissionMode.BUNDLE, unit=unit, bundle_size=bundle_size)


@dataclass(frozen=True)
class PropagationPolicy:
    order: tuple[PropagationMode, ...] = (
        PropagationMode.LOCAL,
        PropagationMode.SCOPED,
        PropagationMode.COHORT,
    )
    max_fragments: int = 4


def PreferLocalThenScopedThenCohort(max_fragments: int = 4) -> PropagationPolicy:
    return PropagationPolicy(max_fragments=max_fragments)


@dataclass(frozen=True)
class FallbackPolicy:
    type: str = "latest_committed_checkpoint"


def LatestCommittedCheckpoint() -> FallbackPolicy:
    return FallbackPolicy()


_ACTION_ALIASES = {
    "rebalance": RepairKind.REBALANCE_WORK.value,
    "rebalance_work": RepairKind.REBALANCE_WORK.value,
    "bypass": RepairKind.BYPASS_UNIT.value,
    "bypass_unit": RepairKind.BYPASS_UNIT.value,
    "drop_replica": RepairKind.DROP_STRUCTURAL_UNIT.value,
    "drop_unit": RepairKind.DROP_STRUCTURAL_UNIT.value,
    "drop_structural_unit": RepairKind.DROP_STRUCTURAL_UNIT.value,
    "swap": RepairKind.SWAP_SPARE.value,
    "swap_spare": RepairKind.SWAP_SPARE.value,
    "admit": RepairKind.ADMIT_UNIT.value,
    "admit_unit": RepairKind.ADMIT_UNIT.value,
    "join": RepairKind.ADMIT_UNIT.value,
    "grow": RepairKind.ADMIT_UNIT.value,
    "grow_replica": RepairKind.ADMIT_UNIT.value,
    "reshard": RepairKind.RESHARD.value,
    "tp_same_shape_swap": RepairKind.SWAP_SPARE.value,
    "tp_reduced_shape_repair": RepairKind.RESHARD.value,
    "checkpoint": RepairKind.RESTORE_CHECKPOINT.value,
    "checkpoint_restore": RepairKind.RESTORE_CHECKPOINT.value,
    "restore_checkpoint": RepairKind.RESTORE_CHECKPOINT.value,
}


@dataclass(frozen=True)
class RecoveryPolicy:
    preserve: dict[str, PreservationMode] = field(
        default_factory=lambda: {
            "params": PreservationMode.EXACT,
            "optimizer": PreservationMode.EXACT,
            "scheduler": PreservationMode.EXACT,
            "rng": PreservationMode.REPLAYABLE,
            "sampler": PreservationMode.REPLAYABLE,
            "activations": PreservationMode.RECOMPUTE,
        }
    )
    allow: set[str] = field(
        default_factory=lambda: {
            RepairKind.REBALANCE_WORK.value,
            RepairKind.BYPASS_UNIT.value,
            RepairKind.DROP_STRUCTURAL_UNIT.value,
            RepairKind.SWAP_SPARE.value,
            RepairKind.ADMIT_UNIT.value,
            RepairKind.RESHARD.value,
            RepairKind.RESTORE_CHECKPOINT.value,
        }
    )
    admission: AdmissionPolicy = field(default_factory=AdmissionPolicy)
    propagation: PropagationPolicy = field(default_factory=PropagationPolicy)
    objective: ObjectiveWeights = field(default_factory=ObjectiveWeights)
    fallback: FallbackPolicy = field(default_factory=FallbackPolicy)
    min_axes: dict[str, int] = field(default_factory=dict)
    valid_sizes: dict[str, set[int] | str] = field(default_factory=dict)
    max_fragments: int = 4
    optimizer_rule: str = "reshard"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        preserve: list[Preservation] | dict[str, str | PreservationMode] | None = None,
        allow: list[RepairKind | str] | set[RepairKind | str] | None = None,
        admission: AdmissionPolicy | None = None,
        propagation: PropagationPolicy | None = None,
        objective: ObjectiveWeights | None = None,
        fallback: FallbackPolicy | None = None,
        min_axes: dict[str, int] | None = None,
        valid_sizes: dict[str, set[int] | str] | None = None,
        max_fragments: int = 4,
        optimizer_rule: str = "reshard",
        **metadata: Any,
    ) -> None:
        object.__setattr__(self, "preserve", self._normalize_preserve(preserve))
        object.__setattr__(self, "allow", self._normalize_allow(allow))
        object.__setattr__(self, "admission", admission or AdmissionPolicy())
        object.__setattr__(self, "propagation", propagation or PropagationPolicy())
        object.__setattr__(self, "objective", objective or ObjectiveWeights())
        object.__setattr__(self, "fallback", fallback or FallbackPolicy())
        object.__setattr__(self, "min_axes", dict(min_axes or {}))
        object.__setattr__(self, "valid_sizes", dict(valid_sizes or {}))
        object.__setattr__(self, "max_fragments", int(max_fragments))
        object.__setattr__(self, "optimizer_rule", optimizer_rule)
        object.__setattr__(self, "metadata", dict(metadata))

    @staticmethod
    def _normalize_preserve(
        preserve: list[Preservation] | dict[str, str | PreservationMode] | None,
    ) -> dict[str, PreservationMode]:
        base = {
            "params": PreservationMode.EXACT,
            "optimizer": PreservationMode.EXACT,
            "scheduler": PreservationMode.EXACT,
            "rng": PreservationMode.REPLAYABLE,
            "sampler": PreservationMode.REPLAYABLE,
            "activations": PreservationMode.RECOMPUTE,
        }
        if preserve is None:
            return base
        if isinstance(preserve, dict):
            base.update({str(k): PreservationMode(str(v)) for k, v in preserve.items()})
            return base
        for item in preserve:
            base[item.name] = item.mode
        return base

    @staticmethod
    def _normalize_allow(
        allow: list[RepairKind | str] | set[RepairKind | str] | None,
    ) -> set[str]:
        if allow is None:
            return {
                RepairKind.REBALANCE_WORK.value,
                RepairKind.BYPASS_UNIT.value,
                RepairKind.DROP_STRUCTURAL_UNIT.value,
                RepairKind.SWAP_SPARE.value,
                RepairKind.ADMIT_UNIT.value,
                RepairKind.RESHARD.value,
                RepairKind.RESTORE_CHECKPOINT.value,
            }
        out: set[str] = set()
        for action in allow:
            value = action.value if isinstance(action, RepairKind) else str(action)
            out.add(_ACTION_ALIASES.get(value, value))
        return out

    def allows(self, action: RepairKind | str) -> bool:
        value = action.value if isinstance(action, RepairKind) else str(action)
        return _ACTION_ALIASES.get(value, value) in self.allow

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RecoveryPolicy":
        data = _load_yaml_like(Path(path).read_text())
        policy_data = data.get("policy", data)
        preserve = policy_data.get("preserve")
        allow = policy_data.get("allow")
        objective = policy_data.get("objective") or {}
        admission_data = policy_data.get("admission") or {}
        propagation_data = policy_data.get("propagation") or {}
        fallback_data = policy_data.get("fallback") or {}
        admission = AdmissionPolicy(
            mode=AdmissionMode(str(admission_data.get("mode", "any"))),
            unit=admission_data.get("unit"),
            bundle_size=admission_data.get("bundle_size"),
        )
        order = tuple(
            PropagationMode(str(item))
            for item in propagation_data.get("order", ["local", "scoped", "cohort"])
        )
        propagation = PropagationPolicy(
            order=order,
            max_fragments=int(propagation_data.get("max_fragments", 4)),
        )
        fallback = FallbackPolicy(type=str(fallback_data.get("type", "latest_committed_checkpoint")))
        return cls(
            preserve=preserve,
            allow=allow,
            admission=admission,
            propagation=propagation,
            objective=Minimize(**objective),
            fallback=fallback,
            max_fragments=int(policy_data.get("max_fragments", propagation.max_fragments)),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "preserve": {k: v.value for k, v in self.preserve.items()},
            "allow": sorted(self.allow),
            "admission": {
                "mode": self.admission.mode.value,
                "unit": self.admission.unit,
                "bundle_size": self.admission.bundle_size,
            },
            "propagation": {
                "order": [item.value for item in self.propagation.order],
                "max_fragments": self.propagation.max_fragments,
            },
            "objective": self.objective.__dict__,
            "fallback": {"type": self.fallback.type},
            "min_axes": dict(self.min_axes),
            "valid_sizes": dict(self.valid_sizes),
            "max_fragments": self.max_fragments,
            "optimizer_rule": self.optimizer_rule,
        }


class Allow:
    RebalanceWork = RepairKind.REBALANCE_WORK
    BypassUnit = RepairKind.BYPASS_UNIT
    DropStructuralUnit = RepairKind.DROP_STRUCTURAL_UNIT
    SwapSpare = RepairKind.SWAP_SPARE
    AdmitUnit = RepairKind.ADMIT_UNIT
    Reshard = RepairKind.RESHARD
    RestoreCheckpoint = RepairKind.RESTORE_CHECKPOINT
    RetryBoundary = RepairKind.RETRY_BOUNDARY


def _load_yaml_like(text: str) -> dict[str, Any]:
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text) or {}
        return loaded
    except Exception:
        return _tiny_yaml(text)


def _tiny_yaml(text: str) -> dict[str, Any]:
    """Small YAML subset parser for policy files when PyYAML is absent."""

    root: dict[str, Any] = {}
    stack: list[tuple[int, Any]] = [(-1, root)]
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if stripped.startswith("- "):
            item = _parse_scalar(stripped[2:].strip())
            if not isinstance(parent, list):
                raise ValueError("list item without list parent in policy YAML")
            parent.append(item)
            continue
        key, sep, value = stripped.partition(":")
        if not sep:
            raise ValueError(f"invalid policy line: {raw}")
        key = key.strip()
        value = value.strip()
        if value == "":
            next_obj: Any = []
            # Heuristic: fields known to be mappings.
            if key in {
                "policy",
                "preserve",
                "admission",
                "propagation",
                "objective",
                "fallback",
            }:
                next_obj = {}
            parent[key] = next_obj
            stack.append((indent, next_obj))
        else:
            parent[key] = _parse_scalar(value)
    return root


def _parse_scalar(value: str) -> Any:
    if value.startswith("[") or value.startswith("{"):
        try:
            return ast.literal_eval(value)
        except Exception:
            return value
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value.strip("\"'")


__all__ = [
    "AdmissionMode",
    "AdmissionPolicy",
    "Allow",
    "BundleAdmission",
    "Exact",
    "FallbackPolicy",
    "LatestCommittedCheckpoint",
    "Minimize",
    "ObjectiveWeights",
    "PreferLocalThenScopedThenCohort",
    "Preservation",
    "PreservationMode",
    "PropagationMode",
    "PropagationPolicy",
    "Recompute",
    "RecoveryPolicy",
    "RepairKind",
    "Replayable",
]
