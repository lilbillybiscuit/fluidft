"""Cost calibration for recovery candidates.

All numeric constants here are derived from measured runs in
``tests/fluidft_seam/results/sweep.jsonl`` and summarized in
``tests/fluidft_seam/results/RESULTS.md`` (8x H200, NVLink, batched cross-
mesh DTensor.redistribute over the FluidFT bridge-PG). Updating those
sweeps should drive updates here, not vice-versa.

Cost terms returned by ``estimate_*`` mirror the names already consumed by
``RecoveryPolicy.objective.score(...)`` (see ``api/policy.py``):

  - ``rollback``: unitless severity (0 = no rollback, 5 = full state revert)
  - ``recovery_time``: seconds (wall-clock)
  - ``data_movement``: gigabytes (chosen so the term stays O(1)–O(50)
    over realistic state sizes; the policy objective weights were tuned
    against this scale, not raw bytes)
  - ``lost_capacity``: fraction in [0, 1]
  - ``risk``: unitless 0–1 scale (admission, swap)
  - ``heterogeneity``: unitless penalty for piecewise-rectangular meshes
  - ``steady_state_slowdown``: fraction in [0, 1]

Prefer the typed ``estimate_*`` constructors over hand-built dicts so that
the constants live in exactly one place.
"""

from __future__ import annotations

from dataclasses import dataclass


# --- Calibration constants (sources cited in module docstring) ---------------

# Effective bandwidth of a batched cross-mesh DTensor reshard over NVLink.
# Median across the 24-run sweep is ~30 GB/s; peak observed 108.5 GB/s on
# xlarge-64x4096. We pick the median as a conservative-ish default.
LIVE_RESHARD_BW_BPS: float = 30e9

# Per-tensor mode (no batching) is ~3x slower at the median; used when the
# planner cannot coalesce, e.g. heterogeneous dtypes that exceed the bridge
# staging buffer.
PER_TENSOR_RESHARD_BW_BPS: float = 10e9

# DCP-style checkpoint (torch.save + fsync + torch.load on a different rank,
# NVMe). Median across the same sweep is ~1 GB/s round-trip.
CHECKPOINT_BW_BPS: float = 1e9

# Fixed overhead per recovery: barrier on the survivor group, plan commit,
# small bookkeeping. From the measured floor on the smallest state (29.5 ms
# at 0.20 GB → ~6 ms unaccounted by bandwidth).
QUIESCE_S: float = 0.005

# Process-group rebuild cost when ranks change. Empirical floor measured at
# group-build time in test_pp_repartition.py harness (~50 ms on H200).
REBUILD_GROUP_S: float = 0.05

# "Full rollback" severity unit. 5 means restore_checkpoint (lost a step);
# 0 means recovery preserved trajectory bit-exactly.
ROLLBACK_FULL: float = 5.0
ROLLBACK_NONE: float = 0.0


@dataclass(frozen=True)
class CostCalibration:
    """Bundled constants. Tests can inject a custom calibration to verify
    formula correctness without depending on production numbers."""

    live_reshard_bw_bps: float = LIVE_RESHARD_BW_BPS
    per_tensor_reshard_bw_bps: float = PER_TENSOR_RESHARD_BW_BPS
    checkpoint_bw_bps: float = CHECKPOINT_BW_BPS
    quiesce_s: float = QUIESCE_S
    rebuild_group_s: float = REBUILD_GROUP_S


_DEFAULT = CostCalibration()


def _bytes_to_gb(b: int | float) -> float:
    """Convert bytes to gigabytes for the data_movement cost term."""
    return float(b) / 1e9


# --- Formulas ----------------------------------------------------------------

def reshard_time_s(
    bytes_moved: int | float,
    *,
    batched: bool = True,
    cal: CostCalibration = _DEFAULT,
) -> float:
    """Wall time for a cross-mesh reshard of ``bytes_moved`` bytes."""
    bw = cal.live_reshard_bw_bps if batched else cal.per_tensor_reshard_bw_bps
    return cal.quiesce_s + float(bytes_moved) / bw


def checkpoint_restore_time_s(
    bytes_to_restore: int | float,
    *,
    cal: CostCalibration = _DEFAULT,
) -> float:
    """Wall time for a checkpoint round-trip over NVMe."""
    return cal.quiesce_s + float(bytes_to_restore) / cal.checkpoint_bw_bps


# --- Recipe builders for the seven recovery actions used today ---------------

def estimate_drop_unit(
    *,
    bytes_to_rebuild: int | float,
    failed_count: int,
    total_count: int,
    cal: CostCalibration = _DEFAULT,
) -> dict[str, float]:
    """Drop-and-rebuild a structural unit (DataParallel rank loss)."""
    return {
        "rollback": ROLLBACK_NONE,
        "recovery_time": cal.rebuild_group_s + reshard_time_s(bytes_to_rebuild, cal=cal),
        "data_movement": _bytes_to_gb(bytes_to_rebuild),
        "lost_capacity": failed_count / max(total_count, 1),
    }


def estimate_swap_spare(
    *,
    bytes_to_rebuild: int | float,
    cal: CostCalibration = _DEFAULT,
) -> dict[str, float]:
    """Swap a degraded unit for a hot spare (admit + transfer state)."""
    return {
        "rollback": ROLLBACK_NONE,
        "recovery_time": cal.rebuild_group_s + reshard_time_s(bytes_to_rebuild, cal=cal),
        "data_movement": _bytes_to_gb(bytes_to_rebuild),
        "risk": 0.1,  # admission risk: the spare may itself fail; small but nonzero
    }


def estimate_admit_unit(
    *,
    bytes_to_warmup: int | float,
    cal: CostCalibration = _DEFAULT,
) -> dict[str, float]:
    """Promote a held spare to active without group rebuild."""
    return {
        "rollback": ROLLBACK_NONE,
        "recovery_time": reshard_time_s(bytes_to_warmup, cal=cal),
        "data_movement": _bytes_to_gb(bytes_to_warmup),
    }


def estimate_hold_spare() -> dict[str, float]:
    """Park a node as a hot spare. No state movement."""
    return {
        "rollback": ROLLBACK_NONE,
        "recovery_time": 0.0,
        "data_movement": 0.0,
        "risk": 0.1,
    }


def estimate_rebalance(min_weight: float) -> dict[str, float]:
    """Reweight DDP all-reduce coefficients on a degraded device. No data
    moves; the cost is steady-state slowdown until the device recovers."""
    return {
        "rollback": ROLLBACK_NONE,
        "steady_state_slowdown": max(0.0, 1.0 - float(min_weight)),
        "recovery_time": 0.0,
        "data_movement": 0.0,
    }


def estimate_bypass(*, degraded_count: int, active_count: int) -> dict[str, float]:
    """Zero a degraded device's contribution; lose its capacity."""
    return {
        "rollback": ROLLBACK_NONE,
        "lost_capacity": degraded_count / max(active_count, 1),
        "recovery_time": 0.0,
        "data_movement": 0.0,
    }


def estimate_tp_reshard_live(
    *,
    bytes_to_move: int | float,
    failed_count: int,
    total_count: int,
    same_shape: bool,
    cal: CostCalibration = _DEFAULT,
) -> dict[str, float]:
    """TP recovery via live cross-mesh reshard. ``same_shape=True`` is the
    spare-assisted Case A (no module rebuild); False is the reduced-shape
    Case B (module rebuild + reshard)."""
    rebuild = 0.0 if same_shape else cal.rebuild_group_s
    return {
        "rollback": ROLLBACK_NONE,
        "recovery_time": rebuild + reshard_time_s(bytes_to_move, cal=cal),
        "data_movement": _bytes_to_gb(bytes_to_move),
        "lost_capacity": failed_count / max(total_count, 1),
        "heterogeneity": 0.0 if same_shape else 1.0,
    }


def estimate_pp_migrate(
    *,
    bytes_to_move: int | float,
    moves_count: int,
    failed_count: int,
    total_count: int,
    cal: CostCalibration = _DEFAULT,
) -> dict[str, float]:
    """Pipeline-parallel layer migration (P2P send/recv between stages)."""
    return {
        "rollback": ROLLBACK_NONE,
        "recovery_time": cal.rebuild_group_s + reshard_time_s(bytes_to_move, cal=cal),
        "data_movement": _bytes_to_gb(bytes_to_move),
        "lost_capacity": failed_count / max(total_count, 1),
        "moves": float(moves_count),
    }


def estimate_checkpoint_restore(
    *,
    bytes_to_restore: int | float,
    cal: CostCalibration = _DEFAULT,
) -> dict[str, float]:
    """Restart-based recovery via checkpoint restore. Highest rollback cost."""
    return {
        "rollback": ROLLBACK_FULL,
        "recovery_time": checkpoint_restore_time_s(bytes_to_restore, cal=cal),
        "data_movement": _bytes_to_gb(bytes_to_restore),
    }


def estimate_repartition_planning_only(
    *,
    bytes_to_restore: int | float,
    cal: CostCalibration = _DEFAULT,
) -> dict[str, float]:
    """A planning-only repartition that lowers to checkpoint restore (FSDP,
    ContextParallel, ExpertParallel today)."""
    return {
        "rollback": ROLLBACK_FULL,
        "recovery_time": checkpoint_restore_time_s(bytes_to_restore, cal=cal),
        "data_movement": _bytes_to_gb(bytes_to_restore),
        "heterogeneity": 1.0,
    }


__all__ = [
    "CostCalibration",
    "LIVE_RESHARD_BW_BPS",
    "PER_TENSOR_RESHARD_BW_BPS",
    "CHECKPOINT_BW_BPS",
    "QUIESCE_S",
    "REBUILD_GROUP_S",
    "ROLLBACK_FULL",
    "ROLLBACK_NONE",
    "reshard_time_s",
    "checkpoint_restore_time_s",
    "estimate_drop_unit",
    "estimate_swap_spare",
    "estimate_admit_unit",
    "estimate_hold_spare",
    "estimate_rebalance",
    "estimate_bypass",
    "estimate_tp_reshard_live",
    "estimate_pp_migrate",
    "estimate_checkpoint_restore",
    "estimate_repartition_planning_only",
]
