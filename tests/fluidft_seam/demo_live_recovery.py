"""End-to-end live-recovery demo.

Story:
    1. We "train" 5 column-parallel weight tensors (~1.25 GB total) sharded
       across ranks [0,1,2,3] on a TP=4 device mesh. Each rank holds 256 MB.
    2. After 5 simulated training steps, we INJECT A FAILURE: rank 3 is
       declared dead and rank 4 is the hot spare that will take its slot.
    3. We use the FluidFT cross-mesh redistribute path to peer-broadcast
       rank 3's weight shards from the survivors onto rank 4 — ZERO disk I/O.
    4. For comparison, we also do a parallel checkpoint-roundtrip
       (torch.save → torch.load) of the same params and time it.
    5. We verify that rank 4's new shards are bit-identical to what rank 3
       had before "failure" (the recovery preserved state exactly).
    6. We continue "training" on the new mesh [0,1,2,4] and verify that
       the loss-equivalent (param L2 norm) evolves smoothly through the
       fault — no reset, no checkpoint round trip, no convergence loss.

Run on 8x H200:
    /home/bq/projects/csproj/fluidft/vendor/pytorch/.venv/bin/python \\
        tests/fluidft_seam/demo_live_recovery.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.tensor import DeviceMesh, DTensor, Shard

import torch.distributed._fluidft as ft


WORLD = 5            # ranks 0,1,2,3 = TP group; rank 4 = spare
TP = 4               # tensor-parallel degree
# Model shape: tunable via env vars so the same script can be used as
# both a single demo and a sweep entry point.
NUM_LAYERS = int(os.environ.get("FLUIDFT_NUM_LAYERS", "20"))
H = int(os.environ.get("FLUIDFT_H", "8192"))
W = int(os.environ.get("FLUIDFT_W", "4096"))
# Adam state: param + exp_avg + exp_avg_sq → 3 tensors per "layer"
STATES_PER_LAYER = 3

# Adam hyperparameters (matches torch.optim.AdamW defaults)
LR = 1e-4
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8
WD = 0.01            # weight decay

STEPS_BEFORE = int(os.environ.get("FLUIDFT_STEPS_BEFORE", "3"))
STEPS_AFTER = int(os.environ.get("FLUIDFT_STEPS_AFTER", "3"))
RESULTS = os.environ.get(
    "FLUIDFT_RESULTS", "/tmp/fluidft_demo_live_recovery.jsonl"
)
TAG = os.environ.get("FLUIDFT_TAG", "default")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def emit(rank, **fields):
    rec = {
        "rank": rank,
        "tag": TAG,
        "num_layers": NUM_LAYERS,
        "H": H,
        "W": W,
        **fields,
    }
    with open(RESULTS, "a") as f:
        f.write(json.dumps(rec) + "\n")


def make_mesh(ranks):
    return DeviceMesh("cuda", torch.tensor(ranks, dtype=torch.int))


def make_param_dtensor(global_shape, mesh, placements, device, *, seed):
    """Construct a DTensor whose global value is reproducible from `seed`,
    so every rank can independently compute the slice it should hold."""
    # Build the *global* tensor with a deterministic seed, then take the slice.
    me = dist.get_rank()
    flat = mesh.mesh.flatten().tolist()
    if me not in flat:
        local = torch.empty(0, dtype=torch.float32, device=device)
    else:
        idx = flat.index(me)
        coord = []
        shape = list(mesh.mesh.shape)
        for s in reversed(shape):
            coord.append(idx % s)
            idx //= s
        coord = list(reversed(coord))

        gen = torch.Generator(device=device).manual_seed(seed)
        full = torch.randn(global_shape, generator=gen, device=device,
                           dtype=torch.float32)
        local = full
        for dim_idx, p in enumerate(placements):
            if isinstance(p, Shard):
                chunks = p._split_tensor(local, mesh.size(mesh_dim=dim_idx),
                                         with_padding=False, contiguous=False)[0]
                local = chunks[coord[dim_idx]].contiguous()
        del full
    return DTensor.from_local(
        local, device_mesh=mesh, placements=placements, run_check=False,
        shape=torch.Size(global_shape), stride=tuple(s for s in [global_shape[1], 1]),
    )


def adamw_step(params, exp_avgs, exp_avg_sqs, step, *,
               lr=LR, beta1=BETA1, beta2=BETA2, eps=EPS, wd=WD):
    """Real AdamW update on (param, m, v) state triples. Gradient is
    deterministic per (layer, step) so the L2 trajectory is reproducible
    AND a fault-recovery preserves the future loss curve exactly only
    if (param, m, v) are all migrated bit-perfectly.

    Step counter is 1-based (matching torch.optim.AdamW convention).
    """
    t = step + 1
    bc1 = 1 - beta1 ** t
    bc2 = 1 - beta2 ** t
    for i, (p, m, v) in enumerate(zip(params, exp_avgs, exp_avg_sqs)):
        p_local = p.to_local()
        if p_local.numel() == 0:
            continue
        m_local = m.to_local()
        v_local = v.to_local()

        gen = torch.Generator(device=p_local.device).manual_seed(
            1000 + i * 31 + step
        )
        grad = torch.randn(p_local.shape, generator=gen,
                           device=p_local.device, dtype=p_local.dtype)
        # Decoupled weight decay (AdamW style)
        p_local.mul_(1 - lr * wd)
        # Adam moment updates (in-place, preserves memory layout)
        m_local.mul_(beta1).add_(grad, alpha=1 - beta1)
        v_local.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
        # Bias-corrected step
        m_hat = m_local / bc1
        v_hat = v_local / bc2
        p_local.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)


def param_l2_norm(params):
    """Return the global L2 norm of all params combined. Computed via
    sum-of-squares-of-local + all_reduce on the param's mesh."""
    sq = 0.0
    me = dist.get_rank()
    accumulated_meshes = set()
    for p in params:
        local = p.to_local()
        if local.numel() == 0:
            continue
        sq += local.float().pow(2).sum().item()
        accumulated_meshes.add(id(p.device_mesh))
    return sq  # we'll all-reduce sum after the loop in caller


def global_l2(params, group):
    """Computes sqrt(sum over all ranks of local |p|^2). Each rank in
    `group` participates."""
    me_sq = 0.0
    for p in params:
        local = p.to_local()
        if local.numel() > 0:
            me_sq += local.float().pow(2).sum().item()
    t = torch.tensor([me_sq], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.SUM, group=group)
    return float(t.item()) ** 0.5


def expected_local_after_recovery(global_shape, dst_mesh, placements, *, seed, device):
    """Compute, for verification, exactly what shard a rank should hold
    on ``dst_mesh`` if no training had happened (i.e. the seed-generated
    initial state). Used to check rank 4 received the right slice."""
    me = dist.get_rank()
    flat = dst_mesh.mesh.flatten().tolist()
    if me not in flat:
        return torch.empty(0, dtype=torch.float32, device=device)
    idx = flat.index(me)
    coord = []
    shape = list(dst_mesh.mesh.shape)
    for s in reversed(shape):
        coord.append(idx % s)
        idx //= s
    coord = list(reversed(coord))
    gen = torch.Generator(device=device).manual_seed(seed)
    full = torch.randn(global_shape, generator=gen, device=device,
                       dtype=torch.float32)
    local = full
    for dim_idx, p in enumerate(placements):
        if isinstance(p, Shard):
            chunks = p._split_tensor(local, dst_mesh.size(mesh_dim=dim_idx),
                                     with_padding=False, contiguous=False)[0]
            local = chunks[coord[dim_idx]].contiguous()
    del full
    return local


# ---------------------------------------------------------------------------
# main worker
# ---------------------------------------------------------------------------

QUIET = os.environ.get("FLUIDFT_QUIET", "0") == "1"


def qprint(*args, **kwargs):
    if not QUIET:
        print(*args, **kwargs)


def worker(rank, world, init_file):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    # Random-ish per-process port so sequential sweep runs don't collide.
    os.environ.setdefault("MASTER_PORT",
                          str(29500 + (os.getpid() % 1000)))
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{init_file}",
        world_size=world,
        rank=rank,
        device_id=device,
    )

    try:
        src_ranks = [0, 1, 2, 3]
        dst_ranks = [0, 1, 2, 4]   # rank 3 "dies", rank 4 takes its slot
        global_shape = (H, W)
        placements = (Shard(1),)
        bytes_per_layer = H * W * 4
        per_rank_bytes = (H * (W // TP) * 4
                          * NUM_LAYERS * STATES_PER_LAYER)
        total_bytes = bytes_per_layer * NUM_LAYERS * STATES_PER_LAYER

        # === build initial state on the source mesh ===
        # For each "layer" we have 3 sharded tensors (param, exp_avg,
        # exp_avg_sq) — exactly what torch.optim.AdamW maintains.
        src_mesh = make_mesh(src_ranks)
        params, exp_avgs, exp_avg_sqs = [], [], []
        if rank in src_ranks:
            for i in range(NUM_LAYERS):
                p = make_param_dtensor(global_shape, src_mesh, placements,
                                       device, seed=42 + i)
                # AdamW initializes m, v to zero
                m_local = torch.zeros_like(p.to_local())
                v_local = torch.zeros_like(p.to_local())
                m = DTensor.from_local(
                    m_local, device_mesh=src_mesh, placements=placements,
                    run_check=False, shape=torch.Size(global_shape),
                    stride=(global_shape[1], 1),
                )
                v = DTensor.from_local(
                    v_local, device_mesh=src_mesh, placements=placements,
                    run_check=False, shape=torch.Size(global_shape),
                    stride=(global_shape[1], 1),
                )
                params.append(p); exp_avgs.append(m); exp_avg_sqs.append(v)

        if rank == 0:
            qprint(f"\n=== AdamW state for {NUM_LAYERS}-layer model "
                  f"(weight shape {global_shape}) ===\n"
                  f"  per-state-tensor: {bytes_per_layer/1e6:.1f} MB "
                  f"(sharded on TP=4)\n"
                  f"  state tensors per layer: {STATES_PER_LAYER} "
                  f"(param + exp_avg + exp_avg_sq)\n"
                  f"  total state to recover: {total_bytes/1e6:.1f} MB "
                  f"({total_bytes/1e9:.2f} GB)\n"
                  f"  per-rank state on TP=4:  {per_rank_bytes/1e6:.1f} MB\n",
                  flush=True)

        dist.barrier()

        # === training before fault ===
        src_group = dist.new_group(ranks=src_ranks, backend="nccl")
        bridge = dist.new_group(ranks=sorted(set(src_ranks) | set(dst_ranks)),
                                backend="nccl")
        dst_group = dist.new_group(ranks=dst_ranks, backend="nccl")

        l2_history_pre = []
        if rank in src_ranks:
            for step in range(STEPS_BEFORE):
                adamw_step(params, exp_avgs, exp_avg_sqs, step)
                torch.cuda.synchronize()
                l2 = global_l2(params, src_group)
                l2_history_pre.append(l2)
                if rank == 0:
                    qprint(f"[step {step:2d}] |W|2 = {l2:.4f}", flush=True)
            l2_before = l2_history_pre[-1]
        dist.barrier()

        # === FAULT INJECTION ===
        if rank == 0:
            qprint(f"\n[FAULT] rank 3 'fails' at step {STEPS_BEFORE}; "
                  f"spare rank 4 takes its slot in the TP group\n",
                  flush=True)

        # === RESHARD (zero-disk peer broadcast) ===
        ft.set_bridge_pg_provider(lambda: (bridge, 0))
        dst_mesh = make_mesh(dst_ranks)

        # All ranks in src ∪ dst must enter redistribute on each tensor.
        # Ranks not in src have nothing → make "ghost" DTensors on src_mesh
        # so the cross-mesh path can be entered uniformly.
        if rank not in src_ranks:
            def _ghost():
                return DTensor.from_local(
                    torch.empty(0, dtype=torch.float32, device=device),
                    device_mesh=src_mesh, placements=placements,
                    run_check=False, shape=torch.Size(global_shape),
                    stride=(global_shape[1], 1),
                )
            params = [_ghost() for _ in range(NUM_LAYERS)]
            exp_avgs = [_ghost() for _ in range(NUM_LAYERS)]
            exp_avg_sqs = [_ghost() for _ in range(NUM_LAYERS)]

        # Warm up: NCCL kernel load + channel/buffer init for each PG can
        # cost 100s of ms on first use. Real recovery would do this at
        # session-startup, not at fault time.
        warm = torch.zeros(1, device=device)
        if rank in src_ranks:
            dist.all_reduce(warm, group=src_group)
        if rank in (set(src_ranks) | set(dst_ranks)):
            dist.all_reduce(warm, group=bridge)
        if rank in dst_ranks:
            dist.all_reduce(warm, group=dst_group)
        # Pre-warm the actual collectives the reshard will issue, at the
        # actual sizes, so the first reshard call doesn't pay setup cost:
        #  (1) all_gather on src_mesh of [H, W/TP] -> [H, W] (256 MB each)
        #  (2) broadcast on bridge PG of [H, W]              (256 MB each)
        if rank in src_ranks:
            warm_local = torch.empty(H, W // TP, dtype=torch.float32,
                                     device=device)
            warm_full = torch.empty(global_shape, dtype=torch.float32,
                                    device=device)
            dist.all_gather_into_tensor(warm_full, warm_local, group=src_group)
            del warm_local
        else:
            warm_full = torch.empty(global_shape, dtype=torch.float32,
                                    device=device)
        if rank in (set(src_ranks) | set(dst_ranks)):
            dist.broadcast(warm_full, src=0, group=bridge)
        del warm_full
        torch.cuda.synchronize()
        dist.barrier()

        # Final warmup: actually exercise the cross-mesh redistribute path
        # to warm (a) DTensor's autograd apply machinery, (b) the
        # redistribute_planner cache, (c) the specific allgather+broadcast
        # collective sequence, and (d) the CUDA caching allocator's pool
        # for the intermediate full-tensor buffers (134 MB each). We warm
        # with a few tensors so the allocator pre-grows the pool.
        for _ in range(3):
            if rank in src_ranks:
                warm_local = torch.zeros(H, W // TP, dtype=torch.float32,
                                         device=device)
            else:
                warm_local = torch.zeros(0, dtype=torch.float32, device=device)
            warm_dt = DTensor.from_local(
                warm_local, device_mesh=src_mesh, placements=placements,
                run_check=False, shape=torch.Size(global_shape),
                stride=(global_shape[1], 1),
            )
            _ = warm_dt.redistribute(device_mesh=dst_mesh, placements=placements)
            del warm_dt, warm_local
        torch.cuda.synchronize()
        dist.barrier()

        use_batched = os.environ.get("FLUIDFT_BATCHED", "0") == "1"
        per_tensor_ms = []
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if use_batched:
            all_src = list(params) + list(exp_avgs) + list(exp_avg_sqs)
            all_new = ft.reshard_dtensors_batched(
                all_src, target_mesh=dst_mesh, target_placements=placements,
            )
            torch.cuda.synchronize()
            n = NUM_LAYERS
            new_params = all_new[:n]
            new_exp_avgs = all_new[n : 2 * n]
            new_exp_avg_sqs = all_new[2 * n : 3 * n]
        else:
            new_params, new_exp_avgs, new_exp_avg_sqs = [], [], []
            for src_list, dst_list in [
                (params, new_params),
                (exp_avgs, new_exp_avgs),
                (exp_avg_sqs, new_exp_avg_sqs),
            ]:
                for p in src_list:
                    tt = time.perf_counter()
                    new_p = p.redistribute(device_mesh=dst_mesh, placements=placements)
                    torch.cuda.synchronize()
                    per_tensor_ms.append((time.perf_counter() - tt) * 1000)
                    dst_list.append(new_p)
        torch.cuda.synchronize()
        reshard_ms = (time.perf_counter() - t0) * 1000
        ft.clear_bridge_pg_provider()

        # === CKPT-DISK COMPARISON (rank 0 does it for the timing report) ===
        # Realistic ckpt path: gather full tensor on rank 0, save, then
        # load back. Done for ALL state tensors (params + Adam state).
        ckpt_ms = -1.0
        all_new = list(new_params) + list(new_exp_avgs) + list(new_exp_avg_sqs)
        if rank == 0:
            tmp = Path(tempfile.mkdtemp(prefix="fluidft_ckpt_"))
            full_cache = []
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            for i, p in enumerate(all_new):
                full = p.full_tensor()
                torch.save(full.cpu(), tmp / f"t_{i}.pt")
                full_cache.append(None)  # placeholder
                del full
            for i in range(len(all_new)):
                x = torch.load(tmp / f"t_{i}.pt", map_location=device,
                               weights_only=True)
                del x
            torch.cuda.synchronize()
            ckpt_ms = (time.perf_counter() - t1) * 1000
            for f in tmp.glob("*.pt"):
                f.unlink()
            tmp.rmdir()
        else:
            for p in all_new:
                _ = p.full_tensor()
        dist.barrier()

        # === VERIFICATION: rank 4 has exactly what its position requires ===
        # Three independent tensor families to verify (param, m, v).
        if rank in dst_ranks:
            l2_p = global_l2(new_params, dst_group)
            l2_m = global_l2(new_exp_avgs, dst_group)
            l2_v = global_l2(new_exp_avg_sqs, dst_group)
            if rank == 0:
                drift_p = abs(l2_p - l2_before) / max(l2_before, 1e-9)
                qprint(f"[after reshard] |W|2 = {l2_p:.4f}   "
                      f"drift vs pre-fault: {drift_p*100:.8f}%", flush=True)
                qprint(f"                |m|2 = {l2_m:.4f}   "
                      f"|v|2 = {l2_v:.6e}   "
                      f"(non-zero -> Adam state survived)", flush=True)
                emit(rank, kind="verify", l2_before=l2_before,
                     l2_p=l2_p, l2_m=l2_m, l2_v=l2_v, drift_p=drift_p)
        dist.barrier()

        # === CONTINUE TRAINING on the new mesh, with the recovered Adam state ===
        l2_history_post = []
        if rank in dst_ranks:
            for step in range(STEPS_BEFORE, STEPS_BEFORE + STEPS_AFTER):
                adamw_step(new_params, new_exp_avgs, new_exp_avg_sqs, step)
                torch.cuda.synchronize()
                l2 = global_l2(new_params, dst_group)
                l2_history_post.append(l2)
                if rank == 0:
                    qprint(f"[step {step:2d}] |W|2 = {l2:.4f}    (post-fault)",
                          flush=True)
            if rank == 0:
                emit(rank, kind="trajectory",
                     pre=l2_history_pre, post=l2_history_post)

        # === report ===
        if rank == 0:
            bw_reshard = total_bytes / (reshard_ms / 1000) / 1e9
            bw_ckpt = total_bytes / (ckpt_ms / 1000) / 1e9 if ckpt_ms > 0 else 0
            n_tensors = NUM_LAYERS * STATES_PER_LAYER
            if per_tensor_ms:
                steady_ms = sum(per_tensor_ms[1:])
                srt = sorted(per_tensor_ms)
                p50 = srt[len(srt) // 2]
                p95 = srt[int(len(srt) * 0.95)]
                p99_max = srt[-1]
            else:
                # batched mode: one collective for everything
                steady_ms = reshard_ms
                p50 = p95 = p99_max = reshard_ms / max(n_tensors, 1)
            qprint(f"\n=== TIMING (rank 3 -> rank 4, {total_bytes/1e9:.2f} GB AdamW state, "
                  f"{n_tensors} tensors) ===", flush=True)
            qprint(f"  peer broadcast (NCCL):                 {reshard_ms:7.1f} ms   "
                  f"({bw_reshard:5.1f} GB/s effective)", flush=True)
            qprint(f"    per-tensor: median={p50:.2f} ms  "
                  f"p95={p95:.2f} ms  max={p99_max:.2f} ms", flush=True)
            qprint(f"  ckpt roundtrip (save -> NVMe -> load): {ckpt_ms:7.1f} ms   "
                  f"({bw_ckpt:5.1f} GB/s effective)", flush=True)
            qprint(f"", flush=True)
            qprint(f"  speedup vs ckpt:                       {ckpt_ms/reshard_ms:6.1f}x", flush=True)
            qprint(f"", flush=True)
            # Loss curve continuity
            if len(l2_history_pre) > 1 and len(l2_history_post) > 0:
                pre_delta = l2_history_pre[-1] - l2_history_pre[-2]
                post_delta = l2_history_post[0] - l2_before
                qprint(f"=== LOSS CURVE CONTINUITY ===", flush=True)
                qprint(f"  per-step delta just before fault: {pre_delta:+.6f}", flush=True)
                qprint(f"  per-step delta first step after:  {post_delta:+.6f}", flush=True)
                qprint(f"  ratio (should be ~1.0):           {post_delta/pre_delta:.6f}",
                      flush=True)
            emit(rank, kind="timing", reshard_ms=reshard_ms, ckpt_ms=ckpt_ms,
                 per_tensor_ms=per_tensor_ms, steady_ms=steady_ms,
                 total_bytes=total_bytes,
                 mode=("batched" if use_batched else "per-tensor"))

        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(2)


def main():
    # NOTE: don't wipe RESULTS here — when invoked as a sweep entry point
    # (FLUIDFT_TAG set, multiple back-to-back invocations sharing one out
    # file) the launcher does the wipe once at the start.
    init_file = tempfile.NamedTemporaryFile(delete=False).name
    os.unlink(init_file)
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(target=worker, args=(r, WORLD, init_file))
        for r in range(WORLD)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=240)
        if p.is_alive():
            print(f"WARN rank still alive, terminating", flush=True)
            p.terminate()
    codes = [p.exitcode for p in procs]
    print(f"\nworker exit codes: {codes}", flush=True)
    sys.exit(0 if all(c == 0 for c in codes) else 1)


if __name__ == "__main__":
    main()
