"""Pre-allocated process-group cache for fast DropUnit recovery.

The dominant cost in `DropUnit` recovery on a Replicated axis is the
`dist.split_group` (or `dist.new_group`) call: 50--70 ms on T4 / NCCL 2.28,
1--5 ms on Hopper. We can hide this cost entirely by pre-building, at
training-loop start, the N "leave-one-out" subgroups -- one per potential
victim rank.

When a rank then fails, the surviving ranks lookup the pre-built subgroup
in O(1) instead of paying the `split_group` cost on the critical path. The
pre-build itself is paid once at startup, before any work begins.

This only applies to single-fault DP recovery; multi-fault paths still
need a fresh `split_group` call (see `examples/dp_multi_fault.py`).

Usage:

    from fluidft.backend.torch.pg_cache import PgCache
    cache = PgCache(world_size=8)
    cache.precompute_dp_leave_one_out()   # builds 8 subgroups upfront

    # Later, on rank 5 failure:
    survivor_pg = cache.get_dp_leave_one_out(victim=5)
    # survivor_pg is already initialized, no NCCL handshake needed at
    # the moment of failure.

The cache is a thin wrapper that owns the resulting ProcessGroup handles;
callers are responsible for releasing groups they no longer need.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Optional

log = logging.getLogger("fluidft.pg_cache")


class PgCache:
    def __init__(
        self,
        world_size: int,
        parent_pg: Optional[Any] = None,
        device: Optional[Any] = None,
    ):
        self.world_size = world_size
        self.parent_pg = parent_pg
        # Device on which to do the warmup collective. If None, pick
        # cuda:LOCAL_RANK (or cuda:0) on demand in `precompute_dp_leave_one_out`.
        self.device = device
        self._dp_loo: dict[int, Any] = {}
        self._warmed: set[int] = set()

    def _resolve_device(self) -> Any:
        if self.device is not None:
            return self.device
        try:
            import os as _os
            import torch
            if torch.cuda.is_available():
                lr = int(_os.environ.get("LOCAL_RANK", "0"))
                return torch.device(f"cuda:{lr % torch.cuda.device_count()}")
            return torch.device("cpu")
        except ImportError:
            return None

    def precompute_dp_leave_one_out(self, *, warmup: bool = False) -> float:
        """Build N subgroups, one per potential victim. Returns wall seconds.

        With `warmup=True`, after building all subgroups we issue a tiny
        `all_reduce` on each to bind its underlying NCCL communicator. The
        first collective on a freshly-split PG pays a per-group lazy-init
        cost (~70 ms on T4) -- without warmup, every recovery via cache
        lookup pays it again on the critical path, which largely defeats
        the point of the cache.

        Warmup is OFF by default because, with the current PyTorch+NCCL
        2.28 build on T4, issuing N back-to-back warmup all_reduces on N
        non-overlapping subgroups can deadlock the launch queue (each rank
        skips the subgroup it is excluded from). On Hopper with NCCL>=2.21
        and `ncclCommShrink`, warmup is unnecessary because the shrink
        primitive is in microseconds and produces an already-bound comm.
        See `examples/bench_split_group.py` and SUMMARY.md for the
        characterization.
        """
        try:
            import torch
            import torch.distributed as dist
        except ImportError:
            log.warning("PgCache: torch.distributed unavailable")
            return 0.0
        if not dist.is_initialized():
            log.warning("PgCache: default PG not initialized; skipping precompute")
            return 0.0

        my_rank = dist.get_rank()

        t0 = time.perf_counter()
        # Phase 1: build all subgroups. Each split_group is collective across
        # the parent PG, so we do them all in a tight loop with no other
        # collectives interleaved.
        for victim in range(self.world_size):
            survivors = [r for r in range(self.world_size) if r != victim]
            pg = None
            if hasattr(dist, "split_group"):
                try:
                    pg = dist.split_group(
                        parent_pg=self.parent_pg, split_ranks=[survivors]
                    )
                except Exception as exc:  # pragma: no cover
                    log.warning(
                        f"PgCache: split_group failed for victim={victim}: {exc}"
                    )
                    pg = None
            if pg is None:
                pg = dist.new_group(ranks=survivors)
            self._dp_loo[victim] = pg

        # Phase 2: warmup each subgroup with a tiny all_reduce to bind the
        # underlying NCCL communicator. The first collective on a freshly-
        # split PG pays a per-group lazy-init cost (~70 ms on T4) -- if we
        # don't do this here, every recovery via cache lookup pays it again
        # on the critical path.
        #
        # We warm the groups SERIALLY and barrier on the parent PG between
        # each warmup. Without the barrier, multiple ranks racing to bind
        # different sub-comms simultaneously can deadlock NCCL's bootstrap
        # on T4 / NCCL 2.28 (the victim rank that's excluded from group V
        # never enters the all_reduce, but can be racing other groups it
        # IS in). Serial + barrier removes the race entirely.
        if warmup:
            device = self._resolve_device()
            if device is not None:
                buf = torch.zeros(1, device=device)
                for victim in range(self.world_size):
                    pg = self._dp_loo.get(victim)
                    if pg is not None and my_rank != victim:
                        try:
                            dist.all_reduce(buf, group=pg)
                            self._warmed.add(victim)
                        except Exception as exc:  # pragma: no cover
                            log.warning(
                                f"PgCache: warmup failed for victim={victim}: {exc}"
                            )
                    # Sync ALL parent ranks (including the victim) before
                    # advancing to the next sub-group's warmup.
                    try:
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        dist.barrier()
                    except Exception:
                        pass
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass
        dt = time.perf_counter() - t0
        log.info(
            f"PgCache: pre-built {len(self._dp_loo)} leave-one-out groups in "
            f"{dt*1000:.1f} ms (amortized {dt*1000/max(self.world_size, 1):.2f} "
            f"ms/group, warmed {len(self._warmed)})"
        )
        return dt

    def get_dp_leave_one_out(self, victim: int) -> Any:
        if victim not in self._dp_loo:
            raise KeyError(
                f"no precomputed leave-one-out PG for victim={victim}; "
                f"did you call precompute_dp_leave_one_out()?"
            )
        return self._dp_loo[victim]

    def has_dp_leave_one_out(self, victim: int) -> bool:
        return victim in self._dp_loo


__all__ = ["PgCache"]
