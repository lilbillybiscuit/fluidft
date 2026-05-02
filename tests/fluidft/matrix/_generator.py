"""Cartesian-product generator for the parametric planner test matrix.

The matrix lets us assert three things across every plausible
(mesh, fault, mechanism, propagation, backend-features, spare) tuple:

1. The planner produces a feasible plan, or correctly emits ``fail_closed``.
2. The chosen plan is the lowest-cost feasible candidate.
3. ``recover()`` returns inside a tight latency budget.

The generator yields ``ScenarioSpec`` instances directly so it composes
with ``fluidft.sim.planner_scenarios.simulate_scenarios`` without a
custom runner.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterator

from fluidft.api.policy import (
    Allow,
    BundleAdmission,
    PropagationMode,
    PropagationPolicy,
)
from fluidft.core.state import RealizationSpec, ResourceEvent
from fluidft.sim.planner_scenarios import ScenarioSpec


# ----------------------------- Mesh shapes ---------------------------------

@dataclass(frozen=True)
class _MeshShape:
    """A small mesh shape used by the matrix.

    ``axes`` keeps insertion order (DP first, TP second, etc.) which the
    realization registration mirrors.
    """

    name: str
    axes: tuple[tuple[str, int], ...]
    realizations: tuple[RealizationSpec, ...]

    @property
    def world_size(self) -> int:
        product = 1
        for _, size in self.axes:
            product *= size
        return product

    def axes_dict(self) -> dict[str, int]:
        return {name: size for name, size in self.axes}


def _shape(name: str, **axes: int) -> _MeshShape:
    items = tuple(axes.items())
    realizations: list[RealizationSpec] = []
    for axis_name, _ in items:
        kind_map = {
            "dp": "data_parallel",
            "tp": "tensor_parallel",
            "pp": "pipeline_parallel",
            "cp": "context_parallel",
            "ep": "expert_parallel",
        }
        kind = kind_map.get(axis_name, axis_name)
        realizations.append(RealizationSpec(f"{axis_name}0", kind, (axis_name,)))
    return _MeshShape(name=name, axes=items, realizations=tuple(realizations))


SMALL_TIER_SHAPES: tuple[_MeshShape, ...] = (
    _shape("dp4", dp=4),
    _shape("dp2_tp2", dp=2, tp=2),
    _shape("dp2_tp4", dp=2, tp=4),
    _shape("dp2_pp2", dp=2, pp=2),
)

LARGE_TIER_SHAPES: tuple[_MeshShape, ...] = SMALL_TIER_SHAPES + (
    _shape("dp4_tp2", dp=4, tp=2),
    _shape("dp4_tp4", dp=4, tp=4),
    _shape("dp2_tp2_pp2", dp=2, tp=2, pp=2),
    _shape("dp2_pp4", dp=2, pp=4),
    _shape("dp4_pp2", dp=4, pp=2),
)


# ----------------------------- Faults --------------------------------------

@dataclass(frozen=True)
class _FaultSpec:
    name: str
    builder: callable  # type: ignore[assignment]
    requires_axis: str | None = None  # require this axis to be present in the mesh
    requires_axis_size: int = 1


def _loss(rank: int) -> ResourceEvent:
    return ResourceEvent.loss(str(rank))


def _degrade(rank: int, alpha: float) -> ResourceEvent:
    return ResourceEvent.degrade(str(rank), alpha)


def _preempt(rank: int, deadline_ms: float) -> ResourceEvent:
    return ResourceEvent.preempt(str(rank), deadline_ms=deadline_ms, observed_at=0.0)


def _axis_loss(axis: str, idx: int) -> ResourceEvent:
    return ResourceEvent.axis_loss(axis, idx)


SMALL_TIER_FAULTS: tuple[_FaultSpec, ...] = (
    _FaultSpec("loss_rank0", lambda mesh: _loss(0)),
    _FaultSpec("loss_lastrank", lambda mesh: _loss(mesh.world_size - 1)),
    _FaultSpec("degrade_mild", lambda mesh: _degrade(0, 0.5)),
    _FaultSpec("degrade_severe", lambda mesh: _degrade(0, 0.1)),
    _FaultSpec(
        "preempt_60s",
        lambda mesh: _preempt(mesh.world_size - 1, deadline_ms=60_000.0),
    ),
)

LARGE_TIER_FAULTS: tuple[_FaultSpec, ...] = SMALL_TIER_FAULTS + (
    _FaultSpec(
        "tp_axis_loss",
        lambda mesh: _axis_loss("tp", 0),
        requires_axis="tp",
        requires_axis_size=2,
    ),
    _FaultSpec(
        "pp_axis_loss",
        lambda mesh: _axis_loss("pp", 0),
        requires_axis="pp",
        requires_axis_size=2,
    ),
)


# ----------------------------- Mechanism subsets --------------------------

@dataclass(frozen=True)
class _MechanismSet:
    name: str
    allow: tuple

    def as_kwargs(self) -> dict:
        return {"allow": list(self.allow)}


_FULL_ALLOW = (
    Allow.RebalanceWork,
    Allow.BypassUnit,
    Allow.DropStructuralUnit,
    Allow.SwapSpare,
    Allow.AdmitUnit,
    Allow.Reshard,
    Allow.RestoreCheckpoint,
)
_NO_CHECKPOINT_ALLOW = tuple(a for a in _FULL_ALLOW if a != Allow.RestoreCheckpoint)
_DROP_ONLY_ALLOW = (Allow.DropStructuralUnit, Allow.RestoreCheckpoint)


SMALL_TIER_MECHANISMS = (
    _MechanismSet("full", _FULL_ALLOW),
    _MechanismSet("drop_only", _DROP_ONLY_ALLOW),
)

LARGE_TIER_MECHANISMS = SMALL_TIER_MECHANISMS + (
    _MechanismSet("no_checkpoint", _NO_CHECKPOINT_ALLOW),
)


# ----------------------------- Propagation orders -------------------------

L = PropagationMode.LOCAL
S = PropagationMode.SCOPED
C = PropagationMode.COHORT

SMALL_TIER_PROPAGATION = (
    ("local_first", (L, S, C)),
    ("cohort_first", (C, S, L)),
)

LARGE_TIER_PROPAGATION = SMALL_TIER_PROPAGATION + (
    ("scoped_first", (S, L, C)),
)


# ----------------------------- Backend features ---------------------------

# Keep small. Sweeping every feature combination explodes the matrix.
SMALL_TIER_BACKEND_FEATURES = (
    ("baseline", frozenset({"weighted_ddp_hook", "dcp_restore"})),
    ("with_live_group", frozenset({"weighted_ddp_hook", "dcp_restore", "live_group_rebuild"})),
)

LARGE_TIER_BACKEND_FEATURES = SMALL_TIER_BACKEND_FEATURES + (
    (
        "full_pp",
        frozenset(
            {
                "weighted_ddp_hook",
                "dcp_restore",
                "live_group_rebuild",
                "pp_live_repartition",
                "pipeline_p2p",
            }
        ),
    ),
)


# ----------------------------- Spare counts --------------------------------

SMALL_TIER_SPARES = (0, 1)
LARGE_TIER_SPARES = (0, 1, 2)


# ----------------------------- Generator -----------------------------------

def _structurally_valid(
    mesh: _MeshShape,
    fault: _FaultSpec,
) -> bool:
    """Filter out combinations that are structurally invalid."""

    if fault.requires_axis is not None:
        axis_dict = mesh.axes_dict()
        if fault.requires_axis not in axis_dict:
            return False
        if axis_dict[fault.requires_axis] < fault.requires_axis_size:
            return False
    return True


def _scenario_id(
    mesh: _MeshShape,
    fault: _FaultSpec,
    mechanism: _MechanismSet,
    propagation_name: str,
    backend_name: str,
    spare_count: int,
) -> str:
    return (
        f"{mesh.name}|{fault.name}|{mechanism.name}|{propagation_name}|{backend_name}|s{spare_count}"
    )


def generate_scenarios(
    *,
    tier: str = "small",
) -> Iterator[ScenarioSpec]:
    """Yield ScenarioSpec instances for the requested tier.

    ``tier="small"`` is the default; CI runs it. ``tier="large"`` is opt-in
    via ``--matrix-large`` and includes more mesh shapes, more faults, and
    a third propagation order.
    """

    if tier == "small":
        shapes = SMALL_TIER_SHAPES
        faults = SMALL_TIER_FAULTS
        mechs = SMALL_TIER_MECHANISMS
        props = SMALL_TIER_PROPAGATION
        feats = SMALL_TIER_BACKEND_FEATURES
        spares = SMALL_TIER_SPARES
    elif tier == "large":
        shapes = LARGE_TIER_SHAPES
        faults = LARGE_TIER_FAULTS
        mechs = LARGE_TIER_MECHANISMS
        props = LARGE_TIER_PROPAGATION
        feats = LARGE_TIER_BACKEND_FEATURES
        spares = LARGE_TIER_SPARES
    else:
        raise ValueError(f"unknown tier {tier!r}")

    for mesh, fault, mech, prop, feat, spare_count in itertools.product(
        shapes, faults, mechs, props, feats, spares
    ):
        if not _structurally_valid(mesh, fault):
            continue
        prop_name, prop_order = prop
        feat_name, feat_set = feat
        scenario_id = _scenario_id(mesh, fault, mech, prop_name, feat_name, spare_count)
        admission = BundleAdmission(unit="replica") if spare_count else None
        policy_metadata = {
            "admission": admission,
            "propagation": PropagationPolicy(order=tuple(prop_order)),
        }
        yield ScenarioSpec(
            id=scenario_id,
            description=f"matrix:{scenario_id}",
            axes=mesh.axes_dict(),
            realizations=mesh.realizations,
            event=fault.builder(mesh),
            backend_features=feat_set,
            committed_checkpoint=True,
            spare_count=spare_count,
            policy_metadata=policy_metadata,
        )
