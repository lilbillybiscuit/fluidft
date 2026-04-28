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
    local_sync: bool = False,
    dry_run: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Rebuild the given process groups.

    use_split: if True, prefer `dist.split_group` (ncclCommSplit, microseconds).
    Falls back to abort+new_group (seconds) when split_group is unavailable or
    fails. This is the dominant cost for shrink-style transitions.

    local_sync: if True, pass ``use_local_synchronization=True`` to the
    ``new_group`` fallback so the call does NOT collective on the parent
    (world) PG. Required on the post-fault recovery path where the world PG
    contains a dead peer and any collective on it would hang. Ignored when
    ``use_split`` succeeds (split_group uses ncclCommSplit which does its
    own local sync within the parent comm's non-dead participants).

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
        if local_sync:
            out[spec.name] = dist.new_group(
                ranks=spec.ranks, backend=spec.backend,
                use_local_synchronization=True,
            )
        else:
            out[spec.name] = dist.new_group(
                ranks=spec.ranks, backend=spec.backend,
            )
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
        with fluidft.backend.torch.ops.bridge_pg(union_pg, publisher_global_rank=0):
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
    from fluidft.compute.optimizer import migrate_opt as _impl

    return _impl(opt_state, target_mesh, target_placements, rule)


# -----------------------------------------------------------------------------
# Shard-axis math for tagged-param shrink (§6 plans, but with raw nn.Parameters
# instead of DTensor).
# -----------------------------------------------------------------------------


def shard_sizes(total: int, tp: int, *, unit: int = 1) -> list[int]:
    """Split ``total`` into ``tp`` shards as evenly as possible at granularity ``unit``.

    Used by ``reshape_tagged_model`` (and directly by users who maintain
    their own hand-rolled TP parameters) to figure out how a tensor of length
    ``total`` should be split across ``tp`` ranks, respecting a granularity
    ``unit`` (e.g. ``head_dim`` for head-aligned attention sharding).

    Examples::
        shard_sizes(12, 3)              -> [4, 4, 4]
        shard_sizes(10, 3)              -> [4, 3, 3]     # first rank gets the extra
        shard_sizes(3584, 3, unit=128)  -> [1280, 1152, 1152]

    Returns a list of length ``tp`` whose sum is ``total``.
    """
    if total % unit != 0:
        raise ValueError(f"total={total} not divisible by unit={unit}")
    n_units = total // unit
    base = n_units // tp
    rem = n_units - base * tp
    return [(base + (1 if i < rem else 0)) * unit for i in range(tp)]


def shard_offsets(sizes: list[int]) -> list[int]:
    """Return the prefix-sum offsets [0, s0, s0+s1, ...] for a size list."""
    out = [0]
    for s in sizes[:-1]:
        out.append(out[-1] + s)
    return out


# -----------------------------------------------------------------------------
# ReshapeTaggedModel  —  native end-to-end TP-shrink for "tagged-param" models
# -----------------------------------------------------------------------------


def _allgather_along_dim(t, pg, dim: int):
    """Allgather ``t`` along ``dim`` on ``pg``. Output concatenates the shards
    from all ranks along that axis. (`t` itself stays on its original device.)
    """
    import torch.distributed as dist

    n = dist.get_world_size(pg)
    if n == 1:
        return t.clone()
    import torch

    parts = [torch.empty_like(t) for _ in range(n)]
    dist.all_gather(parts, t.contiguous(), group=pg)
    return torch.cat(parts, dim=dim)


def gather_sharded_state(
    *,
    model,
    optimizer,
    tp_pg,
    tag_axis_attr: str = "_fluidft_shard_axis",
    tag_unit_attr: str = "_fluidft_shard_unit",
    stage_to_cpu: bool = True,
) -> list[dict]:
    """Phase 1 of tagged-param TP shrink: gather every shard to a full tensor.

    Walks ``model.parameters()`` and, for each tagged parameter (those with
    ``_fluidft_shard_axis`` set to the int dim on which the TP group splits
    the tensor), performs an ``all_gather`` along that axis over ``tp_pg``.
    The result is a CPU-staged (by default) snapshot of the fully-materialised
    logical tensor, along with its AdamW state (``exp_avg`` / ``exp_avg_sq`` /
    ``step``).

    **Every rank** that is currently a member of ``tp_pg`` must call this —
    including the ranks that are about to be dropped by the shrink. After
    this call returns, those dropped ranks may safely exit; survivors proceed
    to phase 2.

    ``stage_to_cpu=True`` (default) keeps peak GPU memory sane for
    multi-GB models: only the shard is on-GPU during the gather, and the
    full tensor is immediately copied to CPU.

    Returns a list, one entry per parameter, preserving ``model.parameters()``
    order. Each entry is a dict with keys:
      * ``kind``: ``"rep"`` (replicated / untagged) or ``"shd"`` (sharded).
      * ``W``: full tensor (on CPU by default).
      * ``m``, ``v``: AdamW moments (or None if the optimizer hasn't stepped yet).
      * ``step``: AdamW step count (Tensor or None).
      * ``axis``: shard axis (int, only for ``kind == "shd"``).
      * ``unit``: shard granularity (int, only for ``kind == "shd"``).
      * ``orig_dtype``: the parameter's dtype before the gather.

    This output is exactly the input shape ``apply_sharded_state`` expects.

    Example::

        # Every rank on the old TP group:
        staged = gather_sharded_state(model=old_model, optimizer=old_opt,
                                       tp_pg=old_tp_pg)
        # Dropped ranks may exit here.
        # Survivors continue to phase 2 (after building a fresh model with
        # the new TP size).
    """
    try:
        import torch
    except ImportError:
        raise RuntimeError("gather_sharded_state requires torch.")

    out: list[dict] = []
    opt_state = getattr(optimizer, "state", None) if optimizer is not None else None

    for p in list(model.parameters()):
        axis = getattr(p, tag_axis_attr, None)
        unit = int(getattr(p, tag_unit_attr, 1))
        st = (opt_state or {}).get(p, {}) if opt_state is not None else {}
        step_val = st.get("step")
        m = st.get("exp_avg")
        v = st.get("exp_avg_sq")

        if axis is None:
            W = p.detach().to("cpu", copy=True) if stage_to_cpu else p.detach().clone()
            m_cpu = (m.detach().to("cpu", copy=True) if (m is not None and stage_to_cpu)
                     else (m.detach().clone() if m is not None else None))
            v_cpu = (v.detach().to("cpu", copy=True) if (v is not None and stage_to_cpu)
                     else (v.detach().clone() if v is not None else None))
            out.append({
                "kind": "rep", "W": W, "m": m_cpu, "v": v_cpu,
                "step": step_val, "axis": None, "unit": 1,
                "orig_dtype": p.dtype,
            })
            continue

        W_full = _allgather_along_dim(p.detach(), tp_pg, dim=axis)
        W_cpu = W_full.to("cpu", copy=True) if stage_to_cpu else W_full
        del W_full
        m_cpu = v_cpu = None
        if m is not None:
            m_full = _allgather_along_dim(m, tp_pg, dim=axis)
            m_cpu = m_full.to("cpu", copy=True) if stage_to_cpu else m_full
            del m_full
        if v is not None:
            v_full = _allgather_along_dim(v, tp_pg, dim=axis)
            v_cpu = v_full.to("cpu", copy=True) if stage_to_cpu else v_full
            del v_full
        out.append({
            "kind": "shd", "W": W_cpu, "m": m_cpu, "v": v_cpu,
            "step": step_val, "axis": axis, "unit": unit,
            "orig_dtype": p.dtype,
        })
    return out


def apply_sharded_state(
    *,
    model,
    optimizer,
    staged: list[dict],
    new_tp_size: int,
    new_tp_rank: int,
    pre_steps_done: Optional[int] = None,
) -> dict:
    """Phase 2 of tagged-param TP shrink: slice full tensors onto a new model.

    Only **survivors** call this. The caller must have already built a fresh
    ``model`` (and fresh ``optimizer`` on its parameters) at the new TP size:
    all per-module bookkeeping that depends on ``tp_size`` (e.g. head counts,
    shard-aligned buffers) must be correct before this call.

    Walks the new model's parameters in the same order as
    ``gather_sharded_state`` did, and for each sharded entry, slices the
    full CPU tensor down to this rank's new shard using
    ``shard_sizes(total, new_tp_size, unit=unit)``. The slice is copied into
    ``p.data``; AdamW ``exp_avg`` / ``exp_avg_sq`` slices are inserted into
    ``optimizer.state[p]``.

    ``pre_steps_done`` overrides the optimizer's step counter (useful if the
    old step tensor didn't survive the phase 1 → phase 2 transition on a
    freshly-allocated optimizer). If None, the gathered ``step`` value is
    used verbatim.

    Returns metrics: ``num_params``, ``num_sharded``, ``num_replicated``,
    ``bytes_written``, ``wall_s``.

    Contract: ``len(list(model.parameters())) == len(staged)``, and the
    order must be identical (it is, for any deterministic ``nn.Module``).
    """
    t0 = time.perf_counter()
    try:
        import torch
    except ImportError:
        raise RuntimeError("apply_sharded_state requires torch.")

    new_params = list(model.parameters())
    if len(new_params) != len(staged):
        raise ValueError(
            f"apply_sharded_state: parameter count mismatch — "
            f"new_model has {len(new_params)} params, staged has {len(staged)}")

    num_sharded = 0
    num_replicated = 0
    bytes_written = 0
    opt_state = getattr(optimizer, "state", None) if optimizer is not None else None

    for new_p, entry in zip(new_params, staged):
        kind = entry["kind"]
        W = entry["W"]
        m = entry["m"]
        v = entry["v"]
        step_val = entry["step"]
        target_device = new_p.device

        if kind == "rep":
            new_p.data.copy_(W.to(target_device, non_blocking=True))
            num_replicated += 1
            if opt_state is not None and (m is not None or step_val is not None):
                st = opt_state.setdefault(new_p, {})
                if m is not None:
                    st["exp_avg"] = m.to(target_device, non_blocking=True).clone()
                if v is not None:
                    st["exp_avg_sq"] = v.to(target_device, non_blocking=True).clone()
                if pre_steps_done is not None:
                    st["step"] = torch.tensor(float(pre_steps_done),
                                              dtype=torch.float32,
                                              device=target_device)
                elif step_val is not None:
                    st["step"] = step_val
            bytes_written += new_p.numel() * new_p.element_size()
            continue

        # Sharded.
        num_sharded += 1
        axis = entry["axis"]
        unit = entry["unit"]
        full_len = W.shape[axis]
        sizes = shard_sizes(full_len, new_tp_size, unit=unit)
        offs = shard_offsets(sizes)
        s = offs[new_tp_rank]
        e = s + sizes[new_tp_rank]
        slc = [slice(None)] * W.dim()
        slc[axis] = slice(s, e)
        slc = tuple(slc)

        new_p.data.copy_(W[slc].to(target_device, non_blocking=True))
        bytes_written += new_p.numel() * new_p.element_size()

        if opt_state is not None:
            st = opt_state.setdefault(new_p, {})
            if pre_steps_done is not None:
                st["step"] = torch.tensor(float(pre_steps_done),
                                          dtype=torch.float32,
                                          device=target_device)
            elif step_val is not None:
                st["step"] = step_val
            if m is not None:
                st["exp_avg"] = m[slc].to(target_device, non_blocking=True).clone()
            if v is not None:
                st["exp_avg_sq"] = v[slc].to(target_device, non_blocking=True).clone()

    try:
        torch.cuda.synchronize()
    except Exception:
        pass

    return {
        "num_params": len(new_params),
        "num_sharded": num_sharded,
        "num_replicated": num_replicated,
        "bytes_written": int(bytes_written),
        "wall_s": time.perf_counter() - t0,
    }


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
    from fluidft.backend.torch.ddp_hook import weighted_allreduce_hook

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
        from fluidft.backend.torch.ddp_hook import weighted_allreduce_hook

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
        :class:`fluidft.compute.objects.Subgroup` instances for the affected scope and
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
