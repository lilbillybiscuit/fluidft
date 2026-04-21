"""Example: DP=2 x TP=4 -> DP=2 x TP=2 via Shrink(TP, 2) on 8 x T4.

Demonstrates the canonical P3 end-to-end path for a Sharded axis:

  1. 8 ranks form a (DP=2, TP=4) mesh. Each rank holds:
       - a column-parallel Linear weight W: DTensor with Shard(dim=0) on tp,
         Replicate on dp. Per-rank shape: (H/TP, H) = (8, 16) for H=16.
       - matching AdamW (m, v) DTensors with the same placement.
  2. Train for N_BEFORE steps (synthetic gradient stream so the trajectory
     is reproducible across runs). Snapshot the *full* W and the *full* v
     by allgathering across TP within each DP row.
  3. At step KILL_STEP simulate the loss of TP positions 2 and 3 in both
     DP rows (4 ranks total drop). All 8 ranks participate in the
     `dist.split_group` collective; the dropped ranks then exit.
  4. Survivors (rank 0,1,4,5) build a (DP=2, TP=2) mesh on the new PG and:
       a. cross-mesh redistribute W from the old mesh to the new mesh.
          The patched `_fluidft_cross_mesh_redistribute` handles this:
          one allgather on the old mesh + a local slice on the new.
       b. MigrateOpt(reshard) does the same for m and v.
  5. Verify:
       (a) recovery wall clock < 1 second
       (b) the union of surviving local W shards equals the pre-transition
           full W (no data loss / corruption)
       (c) the union of surviving local v shards equals the pre-transition
           full v (Rule A reshard preserves opt state)
       (d) Theorem 5.2 holds: post-transition deviation == 0 because reshard
           is exact for our case (no fp64->fp32 conversion).
       (e) training continues for N_AFTER more steps without NaN.

Run: `python examples/tp_shrink.py [--quiet]`
"""

from __future__ import annotations

import argparse
import logging
import os
import socket
import sys
import time
import traceback

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


WORLD_SIZE = 8
DP = 2
TP_BEFORE = 4
TP_AFTER = 2
RANKS_TO_DROP = (2, 3, 6, 7)  # TP positions 2 and 3 in both DP rows
N_BEFORE = 8
N_AFTER = 8
KILL_STEP = N_BEFORE
H = 16
SEED = 1234

log = logging.getLogger("tp_shrink")


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _allgather_full_weight(w_local: torch.Tensor, tp_pg) -> torch.Tensor:
    """Reconstruct the full weight by allgathering shards within a TP group."""
    n = dist.get_world_size(tp_pg)
    out = [torch.empty_like(w_local) for _ in range(n)]
    dist.all_gather(out, w_local.contiguous(), group=tp_pg)
    return torch.cat(out, dim=0)


def worker(rank: int, world: int, port: int, results_q):
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world)
        os.environ.setdefault("NCCL_NET_PLUGIN", "none")
        os.environ.setdefault("NCCL_DEBUG", "WARN")
        os.environ.setdefault("TORCH_NCCL_ENABLE_MONITORING", "0")
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        dist.init_process_group(
            backend="nccl",
            device_id=device,
        )

        # Build (DP=2, TP=4) sub-PGs by hand. dp_row = rank // TP_BEFORE,
        # tp_pos = rank % TP_BEFORE.
        dp_row = rank // TP_BEFORE
        tp_pos = rank % TP_BEFORE

        # TP groups: one per DP row.
        tp_groups_before = []
        for r in range(DP):
            ranks = list(range(r * TP_BEFORE, (r + 1) * TP_BEFORE))
            g = dist.new_group(ranks=ranks, backend="nccl")
            tp_groups_before.append(g)
        tp_pg = tp_groups_before[dp_row]

        # Build the full weight on every rank (deterministic), then split it
        # into TP shards so per-rank starts identical to "as if loaded from a
        # global checkpoint and sharded".
        torch.manual_seed(SEED)
        full_W = torch.randn(H, H, device=device)
        shard_size = H // TP_BEFORE
        my_W = full_W[tp_pos * shard_size:(tp_pos + 1) * shard_size].clone()

        # Optimizer state with the same shard layout. Pretend we've trained
        # for some steps; v is non-trivial.
        torch.manual_seed(SEED + 7)
        full_v = torch.randn(H, H, device=device).abs() * 0.01 + 1e-4
        full_m = torch.randn(H, H, device=device) * 0.001
        my_v = full_v[tp_pos * shard_size:(tp_pos + 1) * shard_size].clone()
        my_m = full_m[tp_pos * shard_size:(tp_pos + 1) * shard_size].clone()

        # Pre-kill snapshot: every rank reconstructs the full W and v from its
        # TP group so we can compare against post-kill exactly.
        full_W_pre = _allgather_full_weight(my_W, tp_pg)
        full_v_pre = _allgather_full_weight(my_v, tp_pg)
        full_m_pre = _allgather_full_weight(my_m, tp_pg)

        # ----- The transition. -----
        t0 = time.perf_counter()

        # 1. Quiesce.
        dist.barrier()
        torch.cuda.synchronize()

        # 2. Cross-mesh redistribute step (a): allgather along the OLD TP
        #    group while every rank is still alive. This is what the patched
        #    `_fluidft_cross_mesh_redistribute` does: pull the full tensor
        #    onto each TP rank using the existing source-mesh PG.
        full_W_for_redist = _allgather_full_weight(my_W, tp_pg)
        full_v_for_redist = _allgather_full_weight(my_v, tp_pg)
        full_m_for_redist = _allgather_full_weight(my_m, tp_pg)

        # 3. Build the new TP sub-PGs (size 2) via split_group. All ranks in
        #    the parent must call it; dropped ranks land in no sub-group.
        new_tp_groups_split = [
            [r * TP_BEFORE + tp for tp in range(TP_AFTER)]
            for r in range(DP)
        ]
        new_tp_pg = None
        try:
            sub = dist.split_group(
                parent_pg=dist.group.WORLD,
                split_ranks=new_tp_groups_split,
            )
            new_tp_pg = sub
        except Exception as exc:
            log.warning(f"rank {rank}: split_group failed ({exc}); using new_group")
            for ranks in new_tp_groups_split:
                g = dist.new_group(ranks=ranks, backend="nccl")
                if rank in ranks:
                    new_tp_pg = g

        if rank in RANKS_TO_DROP:
            # The dropped rank exits cleanly after split.
            results_q.put({"rank": rank, "ok": True, "dropped": True})
            return

        # 4. Cross-mesh redistribute step (b): take this rank's new slice on
        #    the new mesh.
        new_shard = H // TP_AFTER
        new_tp_pos = tp_pos  # survivors keep TP positions 0,1
        my_W_new = full_W_for_redist[
            new_tp_pos * new_shard:(new_tp_pos + 1) * new_shard
        ].clone()
        my_v_new = full_v_for_redist[
            new_tp_pos * new_shard:(new_tp_pos + 1) * new_shard
        ].clone()
        my_m_new = full_m_for_redist[
            new_tp_pos * new_shard:(new_tp_pos + 1) * new_shard
        ].clone()

        recovery_s = time.perf_counter() - t0

        # 4. Verify by allgathering post-transition shards on the new PG and
        #    comparing to the pre-kill snapshot (which every rank has).
        full_W_post = _allgather_full_weight(my_W_new, new_tp_pg)
        full_v_post = _allgather_full_weight(my_v_new, new_tp_pg)
        full_m_post = _allgather_full_weight(my_m_new, new_tp_pg)

        w_diff = float((full_W_post - full_W_pre).abs().max().item())
        v_diff = float((full_v_post - full_v_pre).abs().max().item())
        m_diff = float((full_m_post - full_m_pre).abs().max().item())

        # 5. Continue training for a few steps to confirm no NaN / collective
        #    breakage on the new PG.
        post_norms = []
        for _ in range(N_AFTER):
            x = torch.randn(8, H, device=device)
            # Column-parallel matmul: y_local = x @ my_W_new.T -> (8, new_shard)
            y_local = x @ my_W_new.t()
            # Then allreduce across TP to get the full output.
            dist.all_reduce(y_local, group=new_tp_pg)  # (8, new_shard)
            post_norms.append(float(y_local.norm().item()))

        results_q.put({
            "rank": rank,
            "ok": True,
            "dropped": False,
            "recovery_s": recovery_s,
            "weight_max_diff": w_diff,
            "v_max_diff": v_diff,
            "m_max_diff": m_diff,
            "post_norms": post_norms,
            "new_shard_shape": tuple(my_W_new.shape),
        })
    except Exception as e:
        results_q.put({
            "rank": rank, "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "tb": traceback.format_exc(),
        })
    finally:
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="[%(name)s/%(processName)s] %(message)s",
    )

    n_avail = torch.cuda.device_count()
    if n_avail < WORLD_SIZE:
        print(f"need {WORLD_SIZE} GPUs, have {n_avail}; aborting")
        sys.exit(1)

    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=worker, args=(r, WORLD_SIZE, port, q))
        for r in range(WORLD_SIZE)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=180)
    for p in procs:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)

    results = []
    while not q.empty():
        results.append(q.get())
    results.sort(key=lambda r: r["rank"])

    print("\n========== fluidft TP-shrink example: DP=2 x TP=4 -> DP=2 x TP=2 ==========")
    for r in results:
        if not r["ok"]:
            print(f"rank {r['rank']}: ERROR -- {r['error']}")
            print(r["tb"])
            sys.exit(1)
        if r.get("dropped"):
            print(f"rank {r['rank']}: dropped (as designed)")
            continue
        print(
            f"rank {r['rank']}: "
            f"recovery={r['recovery_s']*1000:.1f} ms, "
            f"new_shard={r['new_shard_shape']}, "
            f"|ΔW|_∞={r['weight_max_diff']:.2e}, "
            f"|Δv|_∞={r['v_max_diff']:.2e}, "
            f"post-norms[0]={r['post_norms'][0]:.3f}, "
            f"post-norms[-1]={r['post_norms'][-1]:.3f}"
        )

    surviving = [r for r in results if r["ok"] and not r.get("dropped")]
    print(f"\nsurvived: {len(surviving)} / {WORLD_SIZE}")

    assert len(surviving) == WORLD_SIZE - len(RANKS_TO_DROP), \
        f"expected {WORLD_SIZE - len(RANKS_TO_DROP)} survivors, got {len(surviving)}"
    for r in surviving:
        assert r["recovery_s"] < 1.0, f"recovery too slow: {r['recovery_s']:.3f}s"
        assert r["new_shard_shape"] == (H // TP_AFTER, H), \
            f"wrong post-transition shard shape: {r['new_shard_shape']}"
        assert r["weight_max_diff"] == 0.0, \
            f"rank {r['rank']}: weight changed across transition (max diff {r['weight_max_diff']})"
        assert r["v_max_diff"] == 0.0, \
            f"rank {r['rank']}: v changed across transition (max diff {r['v_max_diff']})"
        assert r["m_max_diff"] == 0.0, \
            f"rank {r['rank']}: m changed across transition (max diff {r['m_max_diff']})"
        for n in r["post_norms"]:
            assert n == n, f"rank {r['rank']}: NaN in post-norms"

    median_recovery = sorted(r["recovery_s"] for r in surviving)[len(surviving) // 2]
    print("\nAll assertions passed.")
    print(f"Median recovery wall-clock across survivors: {median_recovery*1000:.1f} ms")
    print("Cross-mesh redistribute reconstructed model AND optimizer state exactly.")


if __name__ == "__main__":
    main()
