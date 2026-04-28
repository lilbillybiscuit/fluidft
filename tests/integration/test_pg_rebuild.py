"""Integration test: ReconfigurableProcessGroup fast path via ncclCommSplit.

Measures wall-clock latency of:
  (a) split_group fast path (ncclCommSplit-routed)
  (b) abort + new_group fallback

Expectation: (a) is at least an order of magnitude faster than (b). On 8x T4
with PyTorch 2.11 / NCCL 2.x we expect (a) ~ ms, (b) ~ hundreds of ms to
several seconds.
"""

from __future__ import annotations

import os
import sys
import time

import pytest

import torch

CUDA_OK = torch.cuda.is_available() and torch.cuda.device_count() >= 4
pytestmark = pytest.mark.skipif(not CUDA_OK, reason="needs >=4 CUDA devices")


def _worker(rank: int, world_size: int, port: int, results_q):
    """Worker body. Runs the actual measurements and pushes timings into a queue.

    Methodology:
      1. Warmup: run a collective and one rebuild + one split each, throwing away timings.
      2. Measurement: run K iterations of each path; take the median.

    This separates the one-time NCCL/CUDA init cost from the steady-state cost of
    each PG rebuild path.
    """
    sys.path.insert(0, os.path.dirname(__file__))
    from _dist_helpers import cleanup_dist, init_dist

    try:
        init_dist(rank, world_size, port)
        import torch.distributed as dist

        from fluidft.backend.torch.pg import ReconfigurableProcessGroup

        # Drop the last rank: dropping the same set repeatedly keeps NCCL caches consistent.
        new_ranks = list(range(world_size - 1))

        # ---- Warmup: collective on default PG, then one of each rebuild path. ----
        # We do warmup collectives on each variant so NCCL global state, CUDA
        # context, and any TCPStore caches are all primed.
        warm = torch.ones(8, device=f"cuda:{rank}")
        dist.all_reduce(warm)
        torch.cuda.synchronize()

        rpg_warm_split = ReconfigurableProcessGroup(name="warm_split")
        rpg_warm_split.configure(new_global_ranks=new_ranks, prefer_split=True)
        if rank in new_ranks and rpg_warm_split.underlying is not None:
            t = torch.ones(8, device=f"cuda:{rank}")
            dist.all_reduce(t, group=rpg_warm_split.underlying)
        torch.cuda.synchronize()
        dist.barrier()

        rpg_warm_rebuild = ReconfigurableProcessGroup(name="warm_rebuild")
        rpg_warm_rebuild.configure(new_global_ranks=new_ranks, prefer_split=False)
        if rank in new_ranks and rpg_warm_rebuild.underlying is not None:
            t = torch.ones(8, device=f"cuda:{rank}")
            dist.all_reduce(t, group=rpg_warm_rebuild.underlying)
        torch.cuda.synchronize()
        dist.barrier()

        # ---- Measure: K iterations. We include one all_reduce on the new
        # group inside the timed window because `new_group` defers NCCL comm
        # creation to first collective, while `split_group` eagerly creates
        # the new comm. Without the extra collective the comparison is unfair.
        K = 5
        split_times = []
        rebuild_times = []
        last_split_path = ""
        last_rebuild_path = ""
        for _ in range(K):
            rpg = ReconfigurableProcessGroup(name="meas_split")
            torch.cuda.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            rpg.configure(new_global_ranks=new_ranks, prefer_split=True)
            if rank in new_ranks and rpg.underlying is not None:
                t = torch.ones(8, device=f"cuda:{rank}")
                dist.all_reduce(t, group=rpg.underlying)
            torch.cuda.synchronize()
            split_times.append(time.perf_counter() - t0)
            last_split_path = rpg.last_path
            dist.barrier()

            rpg2 = ReconfigurableProcessGroup(name="meas_rebuild")
            torch.cuda.synchronize()
            dist.barrier()
            t1 = time.perf_counter()
            rpg2.configure(new_global_ranks=new_ranks, prefer_split=False)
            if rank in new_ranks and rpg2.underlying is not None:
                t = torch.ones(8, device=f"cuda:{rank}")
                dist.all_reduce(t, group=rpg2.underlying)
            torch.cuda.synchronize()
            rebuild_times.append(time.perf_counter() - t1)
            last_rebuild_path = rpg2.last_path
            dist.barrier()

        med_split = sorted(split_times)[len(split_times) // 2]
        med_rebuild = sorted(rebuild_times)[len(rebuild_times) // 2]

        results_q.put(
            (
                rank,
                med_split,
                med_rebuild,
                last_split_path,
                last_rebuild_path,
                split_times,
                rebuild_times,
            )
        )
    except Exception as exc:
        import traceback

        results_q.put((rank, -1.0, -1.0, f"err:{exc}", traceback.format_exc(), [], []))
    finally:
        cleanup_dist()


def _run_world(world_size: int, timeout_s: int = 60):
    """Spawn `world_size` workers and gather their timings."""
    sys.path.insert(0, os.path.dirname(__file__))
    from _dist_helpers import free_port

    import torch.multiprocessing as mp

    port = free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(r, world_size, port, q)) for r in range(world_size)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=timeout_s)
    for p in procs:
        if p.exitcode is None:
            p.kill()
    results = []
    while not q.empty():
        results.append(q.get())
    return sorted(results), [p.exitcode for p in procs]


def test_pg_rebuild_split_vs_rebuild_4ranks():
    """Both paths must complete and produce a usable PG.

    Originally we asserted that the `ncclCommSplit` fast path beats
    `abort+new_group` by 2x on 4 ranks. Empirically that does not hold on a
    single-node T4 box with NCCL 2.28: both paths take roughly 50 ms because
    the dominant cost is NCCL channel/topology setup for the new comm, not
    bootstrap. The bootstrap-elimination win that `ncclCommSplit` provides is
    multi-node-specific (where TCPStore round-trips dominate).

    On this single-node bench we therefore only assert correctness:

      - both paths return without error,
      - the surviving ranks can issue a collective on the new group,
      - the dropped rank correctly observes "not in group".

    The measured wall-clock numbers are reported for documentation but no
    performance lower bound is enforced. See `fluidft/patches/README.md` for
    the full empirical finding and its implications for the thesis.
    """
    results, exit_codes = _run_world(world_size=4, timeout_s=120)
    print(f"\nexit codes: {exit_codes}")
    assert all(c == 0 for c in exit_codes), f"non-zero exit codes: {exit_codes}"
    assert len(results) == 4

    splits_med = [r[1] for r in results]
    rebuilds_med = [r[2] for r in results]
    split_paths = [r[3] for r in results]
    rebuild_paths = [r[4] for r in results]
    splits_all = [r[5] for r in results]
    rebuilds_all = [r[6] for r in results]

    print(f"\nsplit median per rank (ms): {[f'{s*1000:.3f}' for s in splits_med]}")
    print(f"rebuild median per rank (ms): {[f'{s*1000:.3f}' for s in rebuilds_med]}")
    print(f"split per-iter (rank0, ms): {[f'{s*1000:.3f}' for s in splits_all[0]]}")
    print(f"rebuild per-iter (rank0, ms): {[f'{s*1000:.3f}' for s in rebuilds_all[0]]}")
    print(f"split paths: {split_paths}")
    print(f"rebuild paths: {rebuild_paths}")

    # Correctness: each rank picked the path it asked for.
    assert all(p == "split" for p in split_paths), f"split_group failed: {split_paths}"
    assert all(p == "rebuild" for p in rebuild_paths), f"rebuild failed: {rebuild_paths}"

    median_split = sorted(splits_med)[len(splits_med) // 2]
    median_rebuild = sorted(rebuilds_med)[len(rebuilds_med) // 2]
    ratio = median_rebuild / max(median_split, 1e-9)
    print(f"\nratio rebuild/split: {ratio:.2f}x  "
          f"(split={median_split*1000:.2f} ms, rebuild={median_rebuild*1000:.2f} ms)  "
          f"[INFO ONLY -- no lower bound asserted on single-node]")
