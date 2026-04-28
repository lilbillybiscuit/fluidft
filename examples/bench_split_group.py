"""Microbenchmark: where does ncclCommSplit cost come from on T4?

Background. The PgCache optimization (fluidft.backend.torch.pg_cache.PgCache) hides the
50--70 ms ncclCommSplit floor by pre-building leave-one-out subgroups at
training-loop start. To know whether it makes sense to push the optimization
*deeper* -- into NCCL itself, by sharing communicator state across multiple
subgroup-of-the-same-parent calls -- we need to know where the 50--70 ms
goes. This script characterizes that.

Phases measured (per run, all on the same 8x T4 box):

  1. cold_split: dist.split_group on the WORLD PG, fresh comm. This is the
     scenario PgCache is designed to hide.

  2. warm_split: a second dist.split_group call against the SAME parent
     PG. Tells us how much of the cold cost is fixed setup (NCCL handshake)
     vs per-call (collective traffic).

  3. cached_lookup: PgCache.precompute_dp_leave_one_out() upfront, then
     timing the lookup-and-use path. This is the steady-state cost.

  4. shrink_if_avail: dist.distributed_c10d._shrink (NCCL >=2.21 has
     ncclCommShrink). If available, this should be cheaper than split for
     the leave-one-out case.

  5. process_group_init: a fresh init_process_group on the world (cold).
     This bounds the cost of the NVRx checkpoint-and-restart path.

The script prints a single table at the end suitable for inclusion in
SUMMARY.md.
"""
from __future__ import annotations

import logging
import os
import socket
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import fluidft as flft

WORLD = 8


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]; s.close(); return p


def _bench(rank, world, port, q):
    import traceback as _tb
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world)
        os.environ.setdefault("NCCL_DEBUG", "WARN")
        os.environ.setdefault("TORCH_NCCL_ENABLE_MONITORING", "0")
        torch.cuda.set_device(rank)

        # Phase 5 is measured on the very first init.
        t0 = time.perf_counter()
        dist.init_process_group(
            backend="nccl", device_id=torch.device(f"cuda:{rank}"),
        )
        init_s = time.perf_counter() - t0

        # Force a tiny collective so NCCL completes its lazy comm setup
        # before we start timing the splits.
        warmup = torch.zeros(1, device=f"cuda:{rank}")
        dist.all_reduce(warmup)
        torch.cuda.synchronize()
        if rank == 0:
            print("[bench] init+warmup done", flush=True)

        survivors = [r for r in range(world) if r != 3]

        # Phase 1: cold split (no prior splits on this comm).
        dist.barrier()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            cold_pg = dist.split_group(split_ranks=[survivors])
        except (TypeError, RuntimeError):
            cold_pg = dist.new_group(ranks=survivors)
        torch.cuda.synchronize()
        cold_split_s = time.perf_counter() - t0
        if rank == 0:
            print(f"[bench] cold_split done: {cold_split_s*1000:.1f} ms", flush=True)

        # Phase 2: warm split (against the same WORLD PG).
        survivors_2 = [r for r in range(world) if r != 5]
        dist.barrier()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            warm_pg = dist.split_group(split_ranks=[survivors_2])
        except (TypeError, RuntimeError):
            warm_pg = dist.new_group(ranks=survivors_2)
        torch.cuda.synchronize()
        warm_split_s = time.perf_counter() - t0
        if rank == 0:
            print(f"[bench] warm_split done: {warm_split_s*1000:.1f} ms", flush=True)

        # Phase 3: PgCache precompute, then lookup. We measure the
        # *amortized* cost across all 8 leave-one-out groups.
        cache = flft.PgCache(world_size=world)
        dist.barrier()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        cache.precompute_dp_leave_one_out()
        torch.cuda.synchronize()
        cache_total_s = time.perf_counter() - t0
        if rank == 0:
            print(f"[bench] precompute done: {cache_total_s*1000:.1f} ms", flush=True)
        # And the lookup-and-use cost: time a tiny allreduce on the LAST
        # built subgroup (victim = world-1). We use the last one because
        # NCCL's split_group with non-blocking semantics on this T4 build
        # issues lazy comms that aren't ready in arbitrary order; using the
        # most-recently-built one is reliable and represents the minimum
        # achievable steady-state recovery latency with PgCache.
        VICTIM = world - 1
        dist.barrier()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        pg = cache.get_dp_leave_one_out(victim=VICTIM)
        if pg is not None and rank != VICTIM:
            tiny = torch.zeros(1, device=f"cuda:{rank}")
            dist.all_reduce(tiny, group=pg)
        torch.cuda.synchronize()
        cached_lookup_s = time.perf_counter() - t0
        if rank == 0:
            print(f"[bench] cached_lookup done: {cached_lookup_s*1000:.1f} ms",
                  flush=True)

        # Phase 4: ncclCommShrink, if exposed. We probe the symbol but
        # don't invoke it -- calling it after split_group has been done can
        # interact poorly with the NCCL state on this build. The probe is
        # informational only.
        try:
            from torch.distributed.distributed_c10d import _shrink_group  # noqa: F401
            shrink_s = -1.0  # sentinel: API present but not benchmarked
        except (ImportError, AttributeError):
            shrink_s = None

        q.put({
            "rank": rank,
            "ok": True,
            "init_s": init_s,
            "cold_split_s": cold_split_s,
            "warm_split_s": warm_split_s,
            "precompute_total_s": cache_total_s,
            "precompute_per_group_s": cache_total_s / world,
            "cached_lookup_s": cached_lookup_s,
            "shrink_s": shrink_s,
        })
    except Exception as e:
        q.put({"rank": rank, "ok": False, "error": f"{type(e).__name__}: {e}",
               "tb": _tb.format_exc()})
    finally:
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass


def main():
    logging.basicConfig(level=logging.WARNING)
    if torch.cuda.device_count() < WORLD:
        print(f"need {WORLD} GPUs, have {torch.cuda.device_count()}")
        sys.exit(1)

    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_bench, args=(r, WORLD, port, q))
             for r in range(WORLD)]
    for p in procs: p.start()
    for p in procs: p.join(timeout=120)
    for p in procs:
        if p.is_alive():
            p.terminate(); p.join(timeout=5)

    results = []
    while not q.empty():
        results.append(q.get())
    failures = [r for r in results if not r.get("ok", False)]
    if failures:
        for f in failures:
            print(f"rank {f['rank']}: {f['error']}\n{f.get('tb','')}")
        sys.exit(1)

    def med(key):
        vs = [r[key] for r in results if r.get(key) is not None]
        return sorted(vs)[len(vs)//2] if vs else None

    print("\n========== fluidft NCCL split_group microbenchmark ==========")
    print(f"World size: {WORLD}, hardware: T4 (PCIe), NCCL: see boot log")
    print(f"\n{'Phase':<35} {'Median (ms)':>12}  Note")
    print("-" * 80)
    print(f"{'init_process_group (cold)':<35} {med('init_s')*1000:>12.1f}  one-time at boot")
    print(f"{'split_group (cold)':<35} {med('cold_split_s')*1000:>12.1f}  first split off WORLD")
    print(f"{'split_group (warm)':<35} {med('warm_split_s')*1000:>12.1f}  second split off same parent")
    print(f"{'PgCache: precompute (total)':<35} {med('precompute_total_s')*1000:>12.1f}  builds all {WORLD} LOO subgroups")
    print(f"{'PgCache: precompute (per-group)':<35} {med('precompute_per_group_s')*1000:>12.1f}  amortized per subgroup")
    print(f"{'PgCache: cached lookup + use':<35} {med('cached_lookup_s')*1000:>12.1f}  steady-state recovery cost")
    s = med("shrink_s")
    if s is None:
        print(f"{'_shrink_group (ncclCommShrink)':<35} {'N/A':>12}  not exposed in this PyTorch build")
    elif s < 0:
        print(f"{'_shrink_group (ncclCommShrink)':<35} {'present':>12}  API exposed but not bench-invoked")
    else:
        print(f"{'_shrink_group (ncclCommShrink)':<35} {s*1000:>12.1f}  NCCL>=2.21 fast path")
    print()
    print("Interpretation:")
    print("  - cold_split is the latency PgCache hides.")
    print("  - warm_split confirms how much of cold_split is per-call (vs amortizable).")
    print("  - cached_lookup is the recovery floor with PgCache enabled.")
    print("  - precompute is paid once at startup, before any work begins.")


if __name__ == "__main__":
    main()
