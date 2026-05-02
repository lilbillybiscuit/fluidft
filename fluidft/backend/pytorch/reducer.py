"""Logical interval gradient reducer (`liverecovery.md` §13).

When DP replicas have heterogeneous TP degrees their parameter shards no longer
align, so the standard DDP all-reduce hook is not correct. This module
implements an interval-wise reducer that:

1. Computes the union of shard breakpoints across all replicas (per tensor).
2. For each interval, gathers the gradient slice from each replica's owner
   rank, computes a weighted average, and scatters the result back to each
   replica's owner.

The V1 implementation is intentionally simple: each replica's owner publishes
its gradient slice via NCCL `broadcast` over a per-replica TP group, then a
cross-replica `all_reduce` (gloo) computes the weighted sum. Optimization to
distributed interval reduce is left for V2.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

logger = logging.getLogger(__name__)


def _torch():
    import torch
    import torch.distributed as dist

    return torch, dist


@dataclass
class ReplicaShardSpec:
    """Where a parameter's shards live for one replica."""

    replica_id: str
    tp_degree: int
    ranks: tuple[int, ...]
    intervals: tuple[tuple[int, int], ...]  # per-TP-rank [start, end) along shard_dim

    @property
    def breakpoints(self) -> tuple[int, ...]:
        out = {0}
        for start, end in self.intervals:
            out.add(int(start))
            out.add(int(end))
        return tuple(sorted(out))


@dataclass
class IntervalContribution:
    interval: tuple[int, int]
    owner_rank_per_replica: dict[str, int]   # replica_id -> rank that owns the slice
    local_offset_per_replica: dict[str, int] # replica_id -> offset within that rank's local shard


def union_breakpoints(specs: Iterable[ReplicaShardSpec]) -> tuple[int, ...]:
    bps: set[int] = set()
    for spec in specs:
        bps.update(spec.breakpoints)
    return tuple(sorted(bps))


def find_owner(
    spec: ReplicaShardSpec, point: int
) -> tuple[int, int] | None:
    """Return (rank, local_offset) for the TP shard containing `point` in `spec`."""
    for tp_index, (start, end) in enumerate(spec.intervals):
        if start <= point < end:
            if tp_index >= len(spec.ranks):
                return None
            return int(spec.ranks[tp_index]), int(point - start)
    return None


def plan_intervals(
    specs: list[ReplicaShardSpec],
) -> list[IntervalContribution]:
    bps = union_breakpoints(specs)
    out: list[IntervalContribution] = []
    for lo, hi in zip(bps[:-1], bps[1:]):
        if hi <= lo:
            continue
        owners: dict[str, int] = {}
        offsets: dict[str, int] = {}
        for spec in specs:
            found = find_owner(spec, lo)
            if found is None:
                continue
            owners[spec.replica_id] = found[0]
            offsets[spec.replica_id] = found[1]
        out.append(
            IntervalContribution(
                interval=(int(lo), int(hi)),
                owner_rank_per_replica=owners,
                local_offset_per_replica=offsets,
            )
        )
    return out


@dataclass
class ReducerStats:
    interval_count: int = 0
    bytes_reduced: int = 0
    wall_s: float = 0.0


@dataclass
class LogicalIntervalReducer:
    """Heterogeneous TP gradient reducer.

    Constructed once per recovery commit. Stays a no-op while all replicas
    remain homogeneous (we still call standard DDP all-reduce in that case).
    """

    rank: int
    weights: dict[str, float]
    cross_replica_group: Any = None   # gloo or nccl group spanning representative ranks
    homogeneous: bool = True
    stats: ReducerStats = field(default_factory=ReducerStats)

    def reduce_grad(
        self,
        *,
        fqn: str,
        grad,
        specs: list[ReplicaShardSpec],
        shard_dim: int,
    ):
        """Reduce one parameter's gradient.

        If `homogeneous`, this just returns `grad` unchanged (caller does
        normal all-reduce). Otherwise, walks per-interval weighted average.
        """
        if self.homogeneous:
            return grad
        torch, dist = _torch()
        plan = plan_intervals(specs)
        t0 = time.perf_counter()
        # Find this rank's local replica
        my_replica_id = next(
            (s.replica_id for s in specs if self.rank in s.ranks),
            None,
        )
        if my_replica_id is None:
            return grad
        my_spec = next(s for s in specs if s.replica_id == my_replica_id)
        # For each interval where my replica's owner rank == self.rank, compute the
        # weighted average across replicas and write back.
        weights = self.weights
        total_weight = float(sum(weights.values())) or 1.0
        for contribution in plan:
            owner = contribution.owner_rank_per_replica.get(my_replica_id)
            if owner != self.rank:
                continue
            length = contribution.interval[1] - contribution.interval[0]
            local_off = contribution.local_offset_per_replica[my_replica_id]
            s = [slice(None)] * grad.dim()
            s[shard_dim] = slice(int(local_off), int(local_off) + int(length))
            local_slice = grad[tuple(s)].contiguous().clone()
            # Weighted contribution from this replica
            local_slice = local_slice * (float(weights.get(my_replica_id, 1.0)) / total_weight)
            # Sum across the cross-replica group (one representative rank per replica)
            if self.cross_replica_group is not None:
                dist.all_reduce(local_slice, op=dist.ReduceOp.SUM, group=self.cross_replica_group)
            with torch.no_grad():
                grad[tuple(s)].copy_(local_slice)
            self.stats.interval_count += 1
            self.stats.bytes_reduced += int(local_slice.numel() * local_slice.element_size())
        self.stats.wall_s += time.perf_counter() - t0
        return grad


def install_logical_reducer(
    *,
    rank: int,
    weights: dict[str, float],
    cross_replica_group: Any = None,
    homogeneous: bool = True,
) -> LogicalIntervalReducer:
    return LogicalIntervalReducer(
        rank=int(rank),
        weights={str(k): float(v) for k, v in weights.items()},
        cross_replica_group=cross_replica_group,
        homogeneous=bool(homogeneous),
    )


__all__ = [
    "IntervalContribution",
    "LogicalIntervalReducer",
    "ReducerStats",
    "ReplicaShardSpec",
    "find_owner",
    "install_logical_reducer",
    "plan_intervals",
    "union_breakpoints",
]
