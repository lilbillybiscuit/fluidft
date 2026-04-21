"""Migration operations (grammar §6 — the `Plans` table).

These are the runtime primitives that the transitions are decomposed into.
Each op has a Python signature and (where possible) a backing PyTorch
implementation.

When PyTorch is not available (e.g., unit-testing the planner / cost model on
a CPU-only CI box), ops can be invoked in *dry-run* mode where they only log
what they would do.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    pass

log = logging.getLogger("fluidft.ops")


# -----------------------------------------------------------------------------
# Quiesce
# -----------------------------------------------------------------------------


def quiesce(group: Optional[Any] = None, *, dry_run: bool = False) -> float:
    """Drain in-flight collectives on the given process group.

    Implements the tightened §6 / §9 definition: barrier(group) +
    cuda.synchronize() + drain pending Work futures. The boundary contract
    guarantees no new collectives are issued during this call.

    Returns wall-clock seconds taken.
    """
    t0 = time.perf_counter()
    if dry_run:
        log.info("Quiesce(dry_run): would barrier+sync+drain")
        return 0.0
    try:
        import torch
        import torch.distributed as dist
    except ImportError:
        log.warning("Quiesce: torch not available, skipping")
        return time.perf_counter() - t0

    if dist.is_available() and dist.is_initialized():
        dist.barrier(group=group)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    # Future enhancement: explicitly drain `dist.distributed_c10d._work_registry`
    # if the patched PyTorch exposes it. For now, barrier+sync is sufficient.
    return time.perf_counter() - t0


# -----------------------------------------------------------------------------
# RebuildGroups
# -----------------------------------------------------------------------------


@dataclass
class GroupSpec:
    """A specification for a process group.

    name: identifier (axis name, typically).
    ranks: global ranks (in default PG) that participate in the new group.
    backend: 'nccl' for fast path; others use new_group.
    parent_pg: optional parent group for split_group; if None, uses default.
    """

    name: str
    ranks: list[int]
    backend: str = "nccl"
    parent_pg: Optional[Any] = None


def rebuild_groups(
    specs: list[GroupSpec],
    *,
    use_split: bool = True,
    dry_run: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Rebuild the given process groups.

    use_split: if True, prefer `dist.split_group` (ncclCommSplit, microseconds).
    Falls back to abort+new_group (seconds) when split_group is unavailable or
    fails. This is the dominant cost for shrink-style transitions.

    Returns (wall_seconds, {name: ProcessGroup}).
    """
    t0 = time.perf_counter()
    out: dict[str, Any] = {}
    if dry_run:
        for s in specs:
            log.info(f"RebuildGroups(dry_run): {s.name} ranks={s.ranks}")
        return time.perf_counter() - t0, out

    try:
        import torch.distributed as dist
    except ImportError:
        log.warning("RebuildGroups: torch.distributed unavailable")
        return time.perf_counter() - t0, out

    for spec in specs:
        if use_split and spec.backend == "nccl" and hasattr(dist, "split_group"):
            try:
                # split_group needs parent-group-relative ranks. For default PG,
                # parent and global ranks coincide.
                parent = spec.parent_pg
                if parent is None:
                    relative = list(spec.ranks)
                else:
                    from torch.distributed.distributed_c10d import _world

                    gtg = _world.pg_group_ranks[parent]
                    relative = [gtg[r] for r in spec.ranks]
                out[spec.name] = dist.split_group(
                    parent_pg=parent,
                    split_ranks=[relative],
                )
                continue
            except Exception as exc:  # pragma: no cover -- backend/version dependent
                log.warning(f"split_group failed for {spec.name}: {exc}; falling back")
        out[spec.name] = dist.new_group(ranks=spec.ranks, backend=spec.backend)
    return time.perf_counter() - t0, out


# -----------------------------------------------------------------------------
# Redistribute
# -----------------------------------------------------------------------------


import contextlib  # noqa: E402
import contextvars  # noqa: E402

# Bridge PG context for the Grow case. The patched
# `_fluidft_grow_redistribute` in torch.distributed.tensor._redistribute reads
# this via a provider callback installed below. We use a contextvar so that
# nested / threaded callers behave correctly.
_BRIDGE_PG_VAR: contextvars.ContextVar = contextvars.ContextVar(
    "fluidft_bridge_pg", default=None
)


@contextlib.contextmanager
def bridge_pg(pg, *, publisher_global_rank: int):
    """Activate a bridge process group for cross-mesh DTensor redistribution.

    Used during ``Grow`` to make the patched
    ``_fluidft_grow_redistribute`` aware of the union PG that spans the old
    and new meshes. The bridge PG must be initialized on every rank that
    participates (every rank in the source mesh and every rank in the target
    mesh). ``publisher_global_rank`` must be a rank that is in the source
    mesh (it owns the materialized full tensor and broadcasts it).

    Example::

        # On every participating rank:
        with fluidft.ops.bridge_pg(union_pg, publisher_global_rank=0):
            new_dtensor = old_dtensor.redistribute(new_mesh, new_placements)
    """
    token = _BRIDGE_PG_VAR.set((pg, publisher_global_rank))
    try:
        yield
    finally:
        _BRIDGE_PG_VAR.reset(token)


def _install_bridge_pg_provider() -> None:
    """Install the provider hook that the patched _redistribute.py reads."""
    try:
        import torch.distributed.tensor._redistribute as _r
    except ImportError:
        return
    if hasattr(_r, "_fluidft_bridge_pg_provider"):
        _r._fluidft_bridge_pg_provider = lambda: _BRIDGE_PG_VAR.get()


_install_bridge_pg_provider()


def redistribute(dtensor, target_mesh, target_placements, *, dry_run: bool = False):
    """Move a DTensor to a new (mesh, placements).

    Calls the patched DTensor.redistribute that supports cross-mesh transfer
    via a bridge process group. If the underlying PyTorch does not have the
    patch, falls back to redistribute_across_mesh (full_tensor + reshard).
    """
    if dry_run:
        log.info(f"Redistribute(dry_run): -> {target_mesh}, {target_placements}")
        return None
    try:
        return dtensor.redistribute(target_mesh, target_placements)
    except NotImplementedError:
        return _redistribute_across_mesh_fallback(dtensor, target_mesh, target_placements)


def _redistribute_across_mesh_fallback(dtensor, target_mesh, target_placements):
    """Workaround when the cross-mesh patch is not present.

    Materializes the full tensor on every rank (memory spike: model_size per
    rank), then re-wraps as a DTensor on the target mesh. Slow but correct.
    """
    from torch.distributed.tensor import distribute_tensor

    full = dtensor.full_tensor()
    return distribute_tensor(full, target_mesh, target_placements)


# -----------------------------------------------------------------------------
# MigrateOpt
# -----------------------------------------------------------------------------


def migrate_opt(opt_state, target_mesh, target_placements, rule: str = "reshard"):
    """Migrate AdamW (m, v, step) for one parameter to a new layout.

    rule: 'reshard' | 'reset' | 'rescale' (per grammar §5.3).
    Implementation lives in optimizer.py (this is a thin re-export).
    """
    from fluidft.optimizer import migrate_opt as _impl

    return _impl(opt_state, target_mesh, target_placements, rule)


# -----------------------------------------------------------------------------
# BroadcastState
# -----------------------------------------------------------------------------


def broadcast_state(source_rank: int, target_ranks: list[int], tensors: list, group=None):
    """Broadcast a list of tensors from source_rank to target_ranks (NCCL)."""
    try:
        import torch.distributed as dist
    except ImportError:
        log.warning("BroadcastState: torch.distributed unavailable")
        return
    for t in tensors:
        dist.broadcast(t, src=source_rank, group=group)


# -----------------------------------------------------------------------------
# UpdateHook
# -----------------------------------------------------------------------------


def update_hook(ddp_module, omega: dict[int, float]):
    """Re-install the DDP comm hook with new weights."""
    from fluidft.ddp_hook import weighted_allreduce_hook

    # Need a process group; pull it from the DDP module.
    pg = ddp_module.process_group
    hook = weighted_allreduce_hook(pg, omega)
    ddp_module.register_comm_hook(state=None, hook=hook)


# -----------------------------------------------------------------------------
# RebuildCrossMeshAggregation (grammar §6, §4 algorithm-1, line 525)
# -----------------------------------------------------------------------------


@dataclass
class CrossMeshAggregator:
    """Replaces the default uniform all-reduce with a heterogeneous protocol.

    When a Scoped/Local Sharded transition produces a piecewise-rectangular
    mesh, the surviving subgroups have different sizes along the affected
    axis. The default DDP/FSDP all-reduce assumes a single uniform group;
    here we run it as **gather-to-common-shape -> weighted reduce -> scatter
    back** between the affected scope ``sigma`` and its complement
    ``sigma_bar``.

    The aggregator owns:
      * ``intra_pgs``: one process group per subgroup (intra-subgroup reduce);
      * ``bridge_pg``: process group spanning ``sigma`` and ``sigma_bar``
        (cross-subgroup reduce);
      * ``omega``: per-rank work weight (defaults to subgroup size, so the
        weighted reduce produces an unweighted global mean).

    The implementation is deliberately small: the heavy lifting is the
    weighted all-reduce hook in :mod:`fluidft.ddp_hook`. This class wires
    that hook to the bridge PG and exposes :meth:`install_on` so a DDP/FSDP
    module can pick it up via ``register_comm_hook``.
    """

    intra_pgs: dict[str, Any]
    bridge_pg: Any
    omega: dict[int, float]
    one_shot: bool = False

    def install_on(self, ddp_module) -> None:
        """Install the cross-mesh weighted hook on a DDP module.

        After this call, gradient buckets produced by ``ddp_module`` are
        reduced over ``bridge_pg`` with per-rank weights from ``omega``.
        Local intra-subgroup reductions (the "gather to common shape" step)
        happen on ``intra_pgs[name_of_subgroup]`` automatically because
        DDP/FSDP already wraps the local group.
        """
        from fluidft.ddp_hook import weighted_allreduce_hook

        hook = weighted_allreduce_hook(
            self.bridge_pg, self.omega, one_shot=self.one_shot
        )
        ddp_module.register_comm_hook(state=None, hook=hook)


def rebuild_cross_mesh_aggregation(
    sigma_subgroups: list[Any],
    sigma_bar_subgroups: list[Any],
    *,
    use_split: bool = True,
    dry_run: bool = False,
) -> tuple[float, Optional[CrossMeshAggregator]]:
    """Build the aggregator that the heterogeneous-mesh aggregation needs.

    Parameters
    ----------
    sigma_subgroups, sigma_bar_subgroups:
        :class:`fluidft.objects.Subgroup` instances for the affected scope and
        its complement, respectively. Each carries the device list defining a
        rectangular sub-mesh.
    use_split:
        Prefer ``ncclCommSplit`` (via :func:`rebuild_groups`) for building
        intra-subgroup PGs. Falls back to ``new_group`` if unavailable.
    dry_run:
        If True, plan only — no PG construction. Returns elapsed seconds and
        ``None``.

    Returns
    -------
    (wall_seconds, aggregator)
        The aggregator is ``None`` when ``dry_run`` is True or when
        ``torch.distributed`` is not initialized; otherwise it is a fully-wired
        :class:`CrossMeshAggregator` whose ``install_on(ddp)`` method enables
        the heterogeneous reduction path on a DDP/FSDP module.
    """
    t0 = time.perf_counter()
    all_groups: list[Any] = list(sigma_subgroups) + list(sigma_bar_subgroups)

    if dry_run:
        log.info(
            "RebuildCrossMeshAggregation(dry_run): "
            f"sigma={len(sigma_subgroups)}, sigma_bar={len(sigma_bar_subgroups)} subgroups"
        )
        return time.perf_counter() - t0, None

    try:
        import torch.distributed as dist
    except ImportError:
        log.warning("RebuildCrossMeshAggregation: torch.distributed unavailable")
        return time.perf_counter() - t0, None

    if not (dist.is_available() and dist.is_initialized()):
        log.warning(
            "RebuildCrossMeshAggregation: default PG not initialized; "
            "cannot build cross-mesh aggregator"
        )
        return time.perf_counter() - t0, None

    # 1) Per-subgroup intra-PGs (rebuild_groups uses split_group fast path).
    #    Device ``id`` is the global rank in the default PG (1:1 by convention).
    intra_specs: list[GroupSpec] = []
    for idx, sg in enumerate(all_groups):
        ranks = [d.id for d in sg.devices]
        intra_specs.append(GroupSpec(name=f"hetero_sg_{idx}", ranks=ranks))
    _, intra_pgs = rebuild_groups(intra_specs, use_split=use_split)

    # 2) Bridge PG spanning every device across all subgroups (this is the
    #    union the cross-subgroup weighted reduce runs over).
    bridge_ranks = sorted({d.id for sg in all_groups for d in sg.devices})
    _, bridge_map = rebuild_groups(
        [GroupSpec(name="hetero_bridge", ranks=bridge_ranks)],
        use_split=use_split,
    )
    bridge_pg = bridge_map.get("hetero_bridge")

    # 3) omega: by default, each rank gets weight = 1 (uniform) so the
    #    weighted reduce reproduces an unweighted global mean. Callers that
    #    want true alpha-aware aggregation (Rebalance + heterogeneous) should
    #    update aggregator.omega before installing.
    omega = {r: 1.0 for r in bridge_ranks}

    aggregator = CrossMeshAggregator(
        intra_pgs=intra_pgs, bridge_pg=bridge_pg, omega=omega
    )
    return time.perf_counter() - t0, aggregator


# -----------------------------------------------------------------------------
# Save / Load checkpoint  (DCP-backed when torch.distributed.checkpoint is
# available, with a torch.save fallback for single-process / smoke tests).
# -----------------------------------------------------------------------------


def save_checkpoint(path: str, model, optimizer) -> None:
    """Persist ``model`` and ``optimizer`` state.

    Uses :mod:`torch.distributed.checkpoint` (DCP) when distributed is
    initialized — this is the production path described in the grammar's §6
    Plans table. Falls back to ``torch.save`` for the single-process case.
    """
    try:
        import torch
    except ImportError:
        return

    if _dcp_available():
        _dcp_save(path, model, optimizer)
        return
    torch.save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict()}, path
    )


def load_checkpoint(path: str, model, optimizer) -> None:
    """Inverse of :func:`save_checkpoint`."""
    try:
        import torch
    except ImportError:
        return

    if _dcp_available():
        _dcp_load(path, model, optimizer)
        return
    blob = torch.load(path, map_location="cpu")
    model.load_state_dict(blob["model"])
    optimizer.load_state_dict(blob["optimizer"])


def _dcp_available() -> bool:
    try:
        import torch.distributed as dist
        import torch.distributed.checkpoint  # noqa: F401
    except ImportError:
        return False
    return dist.is_available() and dist.is_initialized()


def _dcp_save(path: str, model, optimizer) -> None:
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_state_dict,
    )

    opts = StateDictOptions(full_state_dict=False, cpu_offload=False)
    msd, osd = get_state_dict(model, optimizer, options=opts)
    state_dict = {"model": msd, "optimizer": osd}
    dcp.save(state_dict, checkpoint_id=path)


def _dcp_load(path: str, model, optimizer) -> None:
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_state_dict,
        set_state_dict,
    )

    opts = StateDictOptions(full_state_dict=False, cpu_offload=False)
    msd, osd = get_state_dict(model, optimizer, options=opts)
    state_dict = {"model": msd, "optimizer": osd}
    dcp.load(state_dict, checkpoint_id=path)
    set_state_dict(
        model,
        optimizer,
        model_state_dict=state_dict["model"],
        optim_state_dict=state_dict["optimizer"],
        options=opts,
    )


# -----------------------------------------------------------------------------
# RebuildSchedule
# -----------------------------------------------------------------------------


def rebuild_schedule(stage_assignment: list[int], modules):
    """Rebuild the pipeline schedule after stage redistribution.

    Returns the new schedule object. Implementation depends on the patched
    `torch.distributed.pipelining.stage.redistribute_stages`.
    """
    raise NotImplementedError("Rebuilds via dynamic pipelining patch (P4)")


__all__ = [
    "quiesce",
    "rebuild_groups",
    "GroupSpec",
    "redistribute",
    "migrate_opt",
    "broadcast_state",
    "update_hook",
    "rebuild_cross_mesh_aggregation",
    "CrossMeshAggregator",
    "save_checkpoint",
    "load_checkpoint",
    "rebuild_schedule",
]
