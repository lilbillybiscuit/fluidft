"""Analytical cost model (grammar §7).

T(transition) = T_trans + T_steady * R + W_lost + T_hetero(sigma)

The model is intentionally *analytical* (closed-form) so the planner can
enumerate alternatives in microseconds. Empirical calibration constants
(coeff_quiesce, coeff_split, coeff_redistribute, ...) are loaded from a small
profile file; for unit tests we use placeholder values.

The ``T_hetero(sigma)`` term (grammar §7, eq. ``cost(\\phi, S_t)``) accounts for
the per-step overhead of a piecewise-rectangular mesh: cross-mesh weighted
all-reduce, multiple DeviceMeshes, and the gather-to-common-shape protocol
that replaces the default uniform reduce. Under ``Cohort`` scope the mesh
remains rectangular and ``T_hetero = 0``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fluidft.compute.state import TrainingState


# Calibration constants. Replace with profile measurements at run time.
# Times are in seconds; bandwidths in bytes/sec.
DEFAULT_CONSTANTS = {
    # Quiesce: barrier + sync + drain. Mostly fixed, small.
    "quiesce_s": 5e-3,
    # PG rebuild via ncclCommSplit: ~tens of us; via abort+new: ~1-3s.
    "split_s": 5e-3,
    "rebuild_s": 2.0,
    # Redistribute: dominated by data movement.
    "nccl_bw_bps": 50e9,  # 50 GB/s NVLink-class peak
    "fabric_bw_bps": 12.5e9,  # 100 Gb IB
    # Save/load checkpoint
    "ckpt_save_bw_bps": 1e9,  # 1 GB/s SSD
    "ckpt_load_bw_bps": 1e9,
    # Overhead per device participating in BroadcastState.
    "broadcast_per_device_s": 1e-3,
    # Heterogeneous-mesh per-step overhead (grammar §7, T_hetero).
    # Modeled as: a fixed setup cost per subgroup boundary plus a per-step
    # bridge-PG all-reduce surcharge that scales with model size and the
    # bandwidth of the slowest fabric the bridge traverses.
    "hetero_setup_per_boundary_s": 2e-4,
    "hetero_bridge_bw_bps": 12.5e9,  # 100 Gb IB; bridge typically inter-mesh
    "hetero_per_step_overhead_s": 5e-4,  # protocol/dispatch overhead per step
    # Steady-state horizon: how many steps after a transition we amortize
    # T_hetero over. Defaults to one (matches the unit T_steady term in the
    # grammar's cost equation when R=1).
    "remaining_steps": 1,
}


@dataclass
class CostBreakdown:
    """Per-component cost breakdown (informational)."""

    quiesce_s: float = 0.0
    rebuild_s: float = 0.0
    redistribute_s: float = 0.0
    migrate_opt_s: float = 0.0
    broadcast_s: float = 0.0
    save_load_s: float = 0.0
    work_lost_s: float = 0.0  # dropped step's worth of compute
    hetero_s: float = 0.0  # T_hetero(sigma): per-step overhead, amortized

    def total(self) -> float:
        return (
            self.quiesce_s
            + self.rebuild_s
            + self.redistribute_s
            + self.migrate_opt_s
            + self.broadcast_s
            + self.save_load_s
            + self.work_lost_s
            + self.hetero_s
        )


def _model_bytes(state: "TrainingState") -> int:
    from fluidft.compute.state import _per_device_bytes

    total = 0
    for t in state.tensors:
        if t.role == "parameter":
            total += _per_device_bytes(t, state)
    return total


def _t_hetero(
    transition,
    state: "TrainingState",
    constants: dict,
) -> float:
    """T_hetero(sigma) — per-step overhead of a piecewise-rectangular mesh.

    Returns 0 when:
      * the transition has no scope (e.g. ``DropUnit``, ``Bypass``,
        ``Rebalance``, ``Swap``, ``CheckpointFallback``);
      * the transition's scope is ``Cohort`` (post-mesh stays rectangular);
      * the underlying axis is ``Replicated`` (all replicas are identical
        even under non-Cohort scopes; no cross-mesh aggregation needed per
        grammar Algorithm 1, line 524).

    Otherwise returns:
      ``hetero_setup_per_boundary_s * num_boundaries
       + remaining_steps
         * (hetero_per_step_overhead_s
            + model_bytes / hetero_bridge_bw_bps)``

    where ``num_boundaries`` is the number of distinct subgroups produced
    along the affected axis (defaults to 2 for a single Local/Scoped
    transition: the affected scope and its complement).
    """
    scope = getattr(transition, "scope", None)
    if scope is None or scope.is_cohort():
        return 0.0
    axis_name = getattr(transition, "axis_name", None)
    if axis_name is None:
        return 0.0
    from fluidft.compute.axes import Replicated

    try:
        axis = state.mesh.axis(axis_name)
    except (KeyError, AttributeError):
        return 0.0
    if isinstance(axis.type, Replicated):
        return 0.0

    num_boundaries = 2  # affected sigma + its complement
    setup = constants["hetero_setup_per_boundary_s"] * num_boundaries
    per_device = _model_bytes(state)
    bridge_traffic = per_device / constants["hetero_bridge_bw_bps"]
    per_step = constants["hetero_per_step_overhead_s"] + bridge_traffic
    R = constants.get("remaining_steps", 1)
    return setup + R * per_step


def cost(transition, state: "TrainingState", constants: dict = DEFAULT_CONSTANTS) -> CostBreakdown:
    """Estimate the wall-clock cost of `transition` against `state`."""
    from fluidft.compute.transitions import (
        Bypass,
        CheckpointFallback,
        DropUnit,
        Grow,
        Rebalance,
        RepartitionStage,
        Shrink,
        Swap,
    )

    cb = CostBreakdown()
    if isinstance(transition, Bypass):
        # One UpdateHook call: trivial.
        cb.rebuild_s = 1e-4
        return cb
    if isinstance(transition, Rebalance):
        cb.rebuild_s = 1e-4
        return cb
    if isinstance(transition, DropUnit):
        cb.quiesce_s = constants["quiesce_s"]
        cb.rebuild_s = constants["split_s"]  # fast path
        return cb
    if isinstance(transition, RepartitionStage):
        cb.quiesce_s = constants["quiesce_s"]
        cb.rebuild_s = constants["split_s"]
        per_device = _model_bytes(state)
        cb.redistribute_s = per_device / constants["nccl_bw_bps"]
        cb.migrate_opt_s = 2 * cb.redistribute_s
        cb.work_lost_s = 1e-3
        return cb
    if isinstance(transition, Swap):
        cb.quiesce_s = constants["quiesce_s"]
        cb.rebuild_s = constants["rebuild_s"]
        per_device = _model_bytes(state)
        cb.broadcast_s = per_device / constants["nccl_bw_bps"]
        return cb
    if isinstance(transition, Shrink):
        from fluidft.compute.axes import Sharded, Staged

        axis = state.mesh.axis(transition.axis_name)
        cb.quiesce_s = constants["quiesce_s"]
        cb.rebuild_s = constants["split_s"]
        if isinstance(axis.type, (Sharded, Staged)):
            per_device = _model_bytes(state)
            cb.redistribute_s = per_device / constants["nccl_bw_bps"]
            cb.migrate_opt_s = 2 * cb.redistribute_s  # m and v
        cb.hetero_s = _t_hetero(transition, state, constants)
        return cb
    if isinstance(transition, Grow):
        cb.quiesce_s = constants["quiesce_s"]
        cb.rebuild_s = constants["rebuild_s"]
        per_device = _model_bytes(state)
        cb.broadcast_s = per_device / constants["nccl_bw_bps"]
        cb.migrate_opt_s = 2 * cb.broadcast_s
        cb.hetero_s = _t_hetero(transition, state, constants)
        return cb
    if isinstance(transition, CheckpointFallback):
        cb.quiesce_s = constants["quiesce_s"]
        cb.rebuild_s = constants["rebuild_s"]
        per_device = _model_bytes(state)
        cb.save_load_s = (
            per_device / constants["ckpt_save_bw_bps"]
            + per_device / constants["ckpt_load_bw_bps"]
        )
        return cb
    raise NotImplementedError(f"no cost model for {type(transition).__name__}")


__all__ = ["cost", "CostBreakdown", "DEFAULT_CONSTANTS"]
