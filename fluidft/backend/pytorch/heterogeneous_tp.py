"""Heterogeneous-TP layout primitives and slice-based reshard algorithm.

Implements `liverecovery.md` §10 (slice-based TP resharding) and §6 (per-replica
module rebuild). The functions in this module are pure metadata producers; the
NCCL transfers are issued by `peer_transfer.py` and the executor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Literal

from fluidft.core.state import (
    LayoutState,
    RegionKind,
    ReplicaLayout,
    ShardIdentity,
    ShardMap,
    StateRegion,
)


@dataclass(frozen=True)
class SliceMove:
    """One slice transfer in a TP reshard plan (`liverecovery.md` §10)."""

    fqn: str
    region_id: str
    shard_dim: int
    global_interval: tuple[int, int]
    src_rank: int
    dst_rank: int
    src_offset_in_source: int
    dst_offset_in_target: int
    optimizer_slot: str | None = None
    note: Literal["local_reuse", "local_survivor", "peer_replica"] = "peer_replica"

    def as_dict(self) -> dict[str, Any]:
        return {
            "fqn": self.fqn,
            "region_id": self.region_id,
            "shard_dim": int(self.shard_dim),
            "global_interval": list(self.global_interval),
            "src_rank": int(self.src_rank),
            "dst_rank": int(self.dst_rank),
            "src_offset_in_source": int(self.src_offset_in_source),
            "dst_offset_in_target": int(self.dst_offset_in_target),
            "optimizer_slot": self.optimizer_slot,
            "note": self.note,
        }


@dataclass(frozen=True)
class ReshardPlan:
    region_id: str
    fqn: str
    old_tp_degree: int
    new_tp_degree: int
    moves: tuple[SliceMove, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "region_id": self.region_id,
            "fqn": self.fqn,
            "old_tp_degree": int(self.old_tp_degree),
            "new_tp_degree": int(self.new_tp_degree),
            "moves": [m.as_dict() for m in self.moves],
        }


@dataclass(frozen=True)
class HeterogeneousReshardPlan:
    """Per-replica reshard plan; one entry per region that needs slicing."""

    replica_id: str
    old_tp_degree: int
    new_tp_degree: int
    failed_old_indices: tuple[int, ...]
    plans: tuple[ReshardPlan, ...] = ()

    @property
    def total_moves(self) -> int:
        return sum(len(p.moves) for p in self.plans)

    def as_dict(self) -> dict[str, Any]:
        return {
            "replica_id": self.replica_id,
            "old_tp_degree": int(self.old_tp_degree),
            "new_tp_degree": int(self.new_tp_degree),
            "failed_old_indices": list(self.failed_old_indices),
            "plans": [p.as_dict() for p in self.plans],
            "total_moves": self.total_moves,
        }


def shard_interval(N: int, k: int, i: int) -> tuple[int, int]:
    """Even-cuts shard interval (`liverecovery.md` §10).

    For `N` not divisible by `k`, the first `extra = N % k` shards get one
    additional element. Matches `_shard_sizes()` in `dtensor_tp.py`.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    base, extra = divmod(int(N), int(k))
    sizes = [base + (1 if idx < extra else 0) for idx in range(k)]
    start = sum(sizes[:i])
    return start, start + sizes[i]


def _intersect(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int] | None:
    lo = max(a[0], b[0])
    hi = min(a[1], b[1])
    if lo >= hi:
        return None
    return lo, hi


def build_reshard_plan_for_region(
    *,
    fqn: str,
    region_id: str,
    shape: tuple[int, ...],
    shard_dim: int,
    old_tp: int,
    new_tp: int,
    failed_old_indices: Iterable[int],
    old_ranks: tuple[int, ...],
    new_ranks: tuple[int, ...],
    peer_old_ranks: tuple[int, ...],
    optimizer_slot: str | None = None,
) -> ReshardPlan:
    """Compute SliceMoves for one tensor following `liverecovery.md` §10.

    Arguments:
      shape:               full tensor shape.
      shard_dim:           dimension being sharded.
      old_tp, new_tp:      old / new TP degrees within the damaged replica.
      failed_old_indices:  TP indices that failed in the damaged replica.
      old_ranks:           length `old_tp`; rank that *used* to own old shard i.
      new_ranks:           length `new_tp`; rank that *will* own new shard j.
      peer_old_ranks:      length `old_tp`; healthy DP-peer rank that owns the
                           equivalent shard at TP index i in the peer replica.

    For each new shard `j` we walk every old shard `i` whose interval overlaps,
    and emit a SliceMove. Source rank: surviving local rank if `i` is not
    failed, otherwise the DP-peer rank. Destination: `new_ranks[j]`.
    """

    if not shape:
        return ReshardPlan(region_id=region_id, fqn=fqn, old_tp_degree=old_tp, new_tp_degree=new_tp)
    dim = max(0, min(int(shard_dim), len(shape) - 1))
    N = int(shape[dim])
    failed = set(int(i) for i in failed_old_indices)
    moves: list[SliceMove] = []
    for new_j in range(new_tp):
        new_int = shard_interval(N, new_tp, new_j)
        new_start = new_int[0]
        for old_i in range(old_tp):
            old_int = shard_interval(N, old_tp, old_i)
            inter = _intersect(new_int, old_int)
            if inter is None:
                continue
            if old_i in failed:
                if old_i >= len(peer_old_ranks):
                    continue
                src = int(peer_old_ranks[old_i])
                note: Literal["local_reuse", "local_survivor", "peer_replica"] = "peer_replica"
            else:
                if old_i >= len(old_ranks):
                    continue
                src = int(old_ranks[old_i])
                note = "local_survivor"
            dst = int(new_ranks[new_j])
            if src == dst and note == "local_survivor":
                note = "local_reuse"
            src_offset = inter[0] - old_int[0]
            dst_offset = inter[0] - new_start
            moves.append(
                SliceMove(
                    fqn=fqn,
                    region_id=region_id,
                    shard_dim=dim,
                    global_interval=inter,
                    src_rank=src,
                    dst_rank=dst,
                    src_offset_in_source=src_offset,
                    dst_offset_in_target=dst_offset,
                    optimizer_slot=optimizer_slot,
                    note=note,
                )
            )
    return ReshardPlan(
        region_id=region_id,
        fqn=fqn,
        old_tp_degree=old_tp,
        new_tp_degree=new_tp,
        moves=tuple(moves),
    )


def _column_or_row_shard_dim(fqn: str | None) -> int:
    """Default dim for a Qwen-style ColwiseParallel/RowwiseParallel layer."""
    if fqn is None:
        return 0
    name = fqn.lower()
    if name.endswith(("o_proj.weight", "down_proj.weight")):
        return 1  # row-wise (input dimension)
    return 0  # column-wise (output dimension)


def plan_replica_reshard(
    state: LayoutState,
    *,
    damaged_replica: ReplicaLayout,
    peer_replica: ReplicaLayout,
    new_tp: int,
    failed_old_indices: Iterable[int],
    new_ranks: tuple[int, ...] | None = None,
    sharded_dim_for: callable | None = None,
) -> HeterogeneousReshardPlan:
    """Plan an entire damaged-replica reshard from old_tp → new_tp.

    `peer_replica.ranks[i]` is taken to be the rank that owns TP index `i` of
    the same tensor in the healthy DP peer.
    """

    old_tp = damaged_replica.tp_degree
    failed = tuple(sorted(set(int(i) for i in failed_old_indices)))
    survivors = [i for i in range(old_tp) if i not in failed]
    if new_ranks is None:
        # use the first `new_tp` surviving ranks as the target ranks
        survivor_ranks = [
            int(damaged_replica.ranks[i])
            for i in survivors
            if i < len(damaged_replica.ranks)
        ]
        new_ranks = tuple(survivor_ranks[:new_tp])
    if len(new_ranks) != new_tp:
        raise ValueError(
            f"expected {new_tp} new ranks for {damaged_replica.replica_id}, got {len(new_ranks)}"
        )

    plans: list[ReshardPlan] = []
    for region in state.regions.values():
        if not isinstance(region, StateRegion):
            continue
        if str(region.kind) not in {
            RegionKind.PARAM.value,
            RegionKind.OPTIMIZER.value,
            RegionKind.BUFFER.value,
            "RegionKind.PARAM",
            "RegionKind.OPTIMIZER",
            "RegionKind.BUFFER",
        }:
            continue
        if not region.shape:
            continue
        dim = sharded_dim_for(region) if sharded_dim_for else _column_or_row_shard_dim(region.fqn)
        plans.append(
            build_reshard_plan_for_region(
                fqn=region.fqn or region.id,
                region_id=region.id,
                shape=tuple(int(v) for v in region.shape),
                shard_dim=int(dim),
                old_tp=old_tp,
                new_tp=int(new_tp),
                failed_old_indices=failed,
                old_ranks=tuple(int(r) for r in damaged_replica.ranks),
                new_ranks=tuple(int(r) for r in new_ranks),
                peer_old_ranks=tuple(int(r) for r in peer_replica.ranks),
                optimizer_slot=_optimizer_slot_for_region(region),
            )
        )
    return HeterogeneousReshardPlan(
        replica_id=damaged_replica.replica_id,
        old_tp_degree=old_tp,
        new_tp_degree=int(new_tp),
        failed_old_indices=failed,
        plans=tuple(plans),
    )


def _optimizer_slot_for_region(region: StateRegion) -> str | None:
    if str(region.kind) not in {RegionKind.OPTIMIZER.value, "RegionKind.OPTIMIZER"}:
        return None
    fqn = region.fqn or ""
    if "." not in fqn:
        return None
    return fqn.rsplit(".", 1)[1]


def shard_map_for_replica(
    state: LayoutState,
    *,
    replica: ReplicaLayout,
    sharded_dim: int = 0,
    epoch: int | None = None,
) -> ShardMap:
    """Build a ShardMap restricted to one replica with its current TP degree.

    Used to assemble heterogeneous shard maps where R0 has TP=4 shards and R1
    has TP=2 shards on the same set of regions.
    """

    shards: list[ShardIdentity] = []
    tp = max(1, int(replica.tp_degree))
    for region in state.regions.values():
        if not isinstance(region, StateRegion):
            continue
        if str(region.kind) not in {
            RegionKind.PARAM.value,
            RegionKind.OPTIMIZER.value,
            RegionKind.BUFFER.value,
            "RegionKind.PARAM",
            "RegionKind.OPTIMIZER",
            "RegionKind.BUFFER",
        }:
            continue
        if not region.shape:
            continue
        dim = max(0, min(int(sharded_dim), len(region.shape) - 1))
        for tp_index in range(tp):
            start, end = shard_interval(int(region.shape[dim]), tp, tp_index)
            shard_offsets = [0] * len(region.shape)
            shard_shape = list(region.shape)
            shard_offsets[dim] = start
            shard_shape[dim] = end - start
            owner = (int(replica.ranks[tp_index]),) if tp_index < len(replica.ranks) else ()
            shards.append(
                ShardIdentity(
                    logical_tensor_id=region.fqn or region.id,
                    region_id=region.id,
                    fqn=region.fqn,
                    global_shape=tuple(int(v) for v in region.shape),
                    dtype=region.dtype,
                    placement=(f"Shard({dim})",),
                    mesh_name="train",
                    mesh_axis_names=("dp", "tp"),
                    mesh_axis_types=("Replicated", "Sharded"),
                    mesh_shape=(1, tp),
                    shard_offsets=tuple(shard_offsets),
                    shard_shape=tuple(shard_shape),
                    owner_ranks=owner,
                    version=region.version,
                    optimizer_slot_for=_optimizer_slot_for_region(region),
                )
            )
    return ShardMap(epoch=state.epoch if epoch is None else int(epoch), shards=tuple(shards))


__all__ = [
    "HeterogeneousReshardPlan",
    "ReshardPlan",
    "SliceMove",
    "build_reshard_plan_for_region",
    "plan_replica_reshard",
    "shard_interval",
    "shard_map_for_replica",
]
