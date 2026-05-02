"""Hard-failure DP-peer recovery for arbitrary DP/PP/TP arrangements.

This script measures the fast path used when DP redundancy exists:
the failed rank's exact TP shard is copied from the matching data-parallel
peer, so the failed rank does not participate in the recovery collective.

PP is modeled as stage ownership: a tensor belongs to one pipeline stage,
is replicated across the stage's DP dimension, and sharded across its TP
dimension. A single-rank failure therefore repairs one PP stage's local
state. The report records both total model state across PP stages and the
recovered local shard size.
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


WORLD = 8
DP = int(os.environ.get("FLUIDFT_DP", "2"))
PP = int(os.environ.get("FLUIDFT_PP", "1"))
TP = int(os.environ.get("FLUIDFT_TP", "2"))
NUM_LAYERS = int(os.environ.get("FLUIDFT_NUM_LAYERS", "16"))
H = int(os.environ.get("FLUIDFT_H", "4096"))
W = int(os.environ.get("FLUIDFT_W", "3072"))
STATES_PER_LAYER = 3
STEPS_BEFORE = int(os.environ.get("FLUIDFT_STEPS_BEFORE", "3"))
STEPS_AFTER = int(os.environ.get("FLUIDFT_STEPS_AFTER", "3"))
RESULTS = os.environ.get(
    "FLUIDFT_RESULTS", "/tmp/fluidft_arrangement_recovery.jsonl"
)
TAG = os.environ.get("FLUIDFT_TAG", f"dp{DP}-pp{PP}-tp{TP}")
QUIET = os.environ.get("FLUIDFT_QUIET", "0") == "1"

LR = 1e-4
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8
WD = 0.01


def qprint(*args, **kwargs):
    if not QUIET:
        print(*args, **kwargs)


def emit(rank, **fields):
    rec = {
        "rank": rank,
        "tag": TAG,
        "dp": DP,
        "pp": PP,
        "tp": TP,
        "num_layers": NUM_LAYERS,
        "H": H,
        "W": W,
        **fields,
    }
    with open(RESULTS, "a") as f:
        f.write(json.dumps(rec) + "\n")


def ranks_for_stage(stage: int) -> list[int]:
    base = stage * DP * TP
    return [base + dp * TP + tp for dp in range(DP) for tp in range(TP)]


def stage_rank(stage: int, dp_idx: int, tp_idx: int) -> int:
    return stage * DP * TP + dp_idx * TP + tp_idx


def make_local_state(rank: int, device: torch.device):
    stage0 = set(ranks_for_stage(0))
    if rank not in stage0:
        empty = [torch.empty(0, device=device) for _ in range(NUM_LAYERS)]
        return empty, empty.copy(), empty.copy()

    tp_idx = rank % TP
    local_w = W // TP
    params, exp_avgs, exp_avg_sqs = [], [], []
    for layer in range(NUM_LAYERS):
        gen = torch.Generator(device=device).manual_seed(42 + layer)
        # Build only this rank's logical shard deterministically.
        # The data is replicated across DP because the seed and TP coord match.
        full = torch.randn((H, W), generator=gen, device=device)
        local = full[:, tp_idx * local_w : (tp_idx + 1) * local_w].contiguous()
        del full
        params.append(local)
        exp_avgs.append(torch.zeros_like(local))
        exp_avg_sqs.append(torch.zeros_like(local))
    return params, exp_avgs, exp_avg_sqs


def adamw_step(params, exp_avgs, exp_avg_sqs, step):
    t = step + 1
    bc1 = 1 - BETA1 ** t
    bc2 = 1 - BETA2 ** t
    for idx, (param, m, v) in enumerate(zip(params, exp_avgs, exp_avg_sqs)):
        if param.numel() == 0:
            continue
        gen = torch.Generator(device=param.device).manual_seed(1000 + idx * 31 + step)
        grad = torch.randn(param.shape, generator=gen, device=param.device)
        param.mul_(1 - LR * WD)
        m.mul_(BETA1).add_(grad, alpha=1 - BETA1)
        v.mul_(BETA2).addcmul_(grad, grad, value=1 - BETA2)
        param.addcdiv_(m / bc1, (v / bc2).sqrt().add_(EPS), value=-LR)


def row_l2(params, group):
    sq = 0.0
    for param in params:
        if param.numel() > 0:
            sq += param.float().pow(2).sum().item()
    value = torch.tensor([sq], device="cuda")
    dist.all_reduce(value, op=dist.ReduceOp.SUM, group=group)
    return float(value.item()) ** 0.5


def flatten_state(params, exp_avgs, exp_avg_sqs):
    tensors = list(params) + list(exp_avgs) + list(exp_avg_sqs)
    sizes = [tensor.numel() for tensor in tensors]
    offsets = [0]
    for size in sizes:
        offsets.append(offsets[-1] + int(size))
    buf = torch.empty(offsets[-1], dtype=torch.float32, device=tensors[0].device)
    for idx, tensor in enumerate(tensors):
        buf[offsets[idx] : offsets[idx + 1]].copy_(tensor.reshape(-1))
    return buf, offsets, [tuple(t.shape) for t in tensors]


def unflatten_state(buf, offsets, shapes):
    out = []
    for idx, shape in enumerate(shapes):
        out.append(buf[offsets[idx] : offsets[idx + 1]].view(shape).contiguous())
    n = NUM_LAYERS
    return out[:n], out[n : 2 * n], out[2 * n : 3 * n]


def disk_roundtrip(params, exp_avgs, exp_avg_sqs, root: str, device: torch.device):
    rank = dist.get_rank()
    donor = stage_rank(0, 1, TP - 1)
    spare = PP * DP * TP
    path = Path(root)
    tensors = list(params) + list(exp_avgs) + list(exp_avg_sqs)
    if rank == donor:
        path.mkdir(parents=True, exist_ok=True)
        for idx, tensor in enumerate(tensors):
            torch.save(tensor.cpu(), path / f"t_{idx}.pt")
    dist.barrier()

    start = time.perf_counter()
    if rank == spare:
        for idx in range(len(tensors)):
            tensor = torch.load(path / f"t_{idx}.pt", map_location=device, weights_only=True)
            del tensor
        torch.cuda.synchronize()
    read_ms = (time.perf_counter() - start) * 1000 if rank == spare else 0.0
    dist.barrier()

    if rank == donor:
        for item in path.glob("*.pt"):
            item.unlink()
        path.rmdir()
    value = torch.tensor([read_ms], device=device)
    dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return float(value.item())


def worker(rank: int, world: int, init_file: str, ckpt_root: str):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(29800 + (os.getppid() % 1000)))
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
        if DP < 2:
            raise ValueError("DP must be >= 2 for DP-peer recovery")
        if W % TP != 0:
            raise ValueError(f"W={W} must be divisible by TP={TP}")
        source_size = PP * DP * TP
        if source_size >= WORLD:
            raise ValueError("arrangement needs at least one spare rank")

        failed = stage_rank(0, 0, TP - 1)
        donor = stage_rank(0, 1, TP - 1)
        spare = source_size
        src_row0 = [stage_rank(0, 0, tp) for tp in range(TP)]
        dst_row0 = [spare if rank_ == failed else rank_ for rank_ in src_row0]
        report_rank = dst_row0[0]
        pair_group = dist.new_group(ranks=[donor, spare], backend="nccl")
        src_group = dist.new_group(ranks=src_row0, backend="nccl")
        dst_group = dist.new_group(ranks=dst_row0, backend="nccl")

        params, exp_avgs, exp_avg_sqs = make_local_state(rank, device)
        if rank == 0:
            stage_bytes = NUM_LAYERS * H * W * STATES_PER_LAYER * 4
            total_bytes = stage_bytes * PP
            recovered_bytes = stage_bytes / TP
            qprint(
                f"\n=== arrangement DP={DP} PP={PP} TP={TP} ===\n"
                f"  failed={failed}, donor={donor}, spare={spare}\n"
                f"  model state={total_bytes / 1e9:.2f} GB; "
                f"recovered local shard={recovered_bytes / 1e9:.2f} GB",
                flush=True,
            )

        pre = []
        if rank in src_row0:
            for step in range(STEPS_BEFORE):
                adamw_step(params, exp_avgs, exp_avg_sqs, step)
                torch.cuda.synchronize()
                pre.append(row_l2(params, src_group))
        elif rank in set(ranks_for_stage(0)) - set(src_row0):
            for step in range(STEPS_BEFORE):
                adamw_step(params, exp_avgs, exp_avg_sqs, step)
                torch.cuda.synchronize()
        dist.barrier()
        l2_before = pre[-1] if rank == 0 else 0.0
        pre_delta = pre[-1] - pre[-2] if rank in src_row0 and len(pre) >= 2 else 0.0
        metrics = torch.tensor([l2_before, pre_delta], device=device)
        dist.broadcast(metrics, src=src_row0[0])
        l2_before = float(metrics[0].item())
        pre_delta = float(metrics[1].item())

        # Warm the exact donor->spare collective shape so measured recovery
        # reflects steady-state failover, not first-use NCCL setup.
        local_shape = (H, W // TP)
        n_tensors = NUM_LAYERS * STATES_PER_LAYER
        n_per_tensor = local_shape[0] * local_shape[1]
        total_numel = n_tensors * n_per_tensor
        if rank == donor:
            warm = torch.empty(total_numel, dtype=torch.float32, device=device)
        elif rank == spare:
            warm = torch.empty(total_numel, dtype=torch.float32, device=device)
        else:
            warm = None
        if rank in (donor, spare):
            dist.broadcast(warm, src=donor, group=pair_group)
        torch.cuda.synchronize()
        dist.barrier()

        # Recovery: donor -> spare only. Failed rank is not in this collective.
        torch.cuda.synchronize()
        start = time.perf_counter()
        if rank == donor:
            buf, offsets, shapes = flatten_state(params, exp_avgs, exp_avg_sqs)
        elif rank == spare:
            offsets = [idx * n_per_tensor for idx in range(n_tensors + 1)]
            shapes = [local_shape for _ in range(n_tensors)]
            buf = torch.empty(total_numel, dtype=torch.float32, device=device)
        else:
            buf = None
            offsets = []
            shapes = []
        if rank in (donor, spare):
            dist.broadcast(buf, src=donor, group=pair_group)
        torch.cuda.synchronize()
        local_recover_ms = (time.perf_counter() - start) * 1000
        value = torch.tensor([local_recover_ms], device=device)
        dist.all_reduce(value, op=dist.ReduceOp.MAX)
        recover_ms = float(value.item())

        if rank == spare:
            new_params, new_exp_avgs, new_exp_avg_sqs = unflatten_state(
                buf, offsets, shapes
            )
        elif rank in dst_row0 or rank in (set(ranks_for_stage(0)) - {failed}):
            new_params, new_exp_avgs, new_exp_avg_sqs = params, exp_avgs, exp_avg_sqs
        else:
            new_params, new_exp_avgs, new_exp_avg_sqs = [], [], []

        post_verify_l2 = 0.0
        if rank in dst_row0:
            post_verify_l2 = row_l2(new_params, dst_group)
        if rank == report_rank:
            drift = abs(post_verify_l2 - l2_before) / max(l2_before, 1e-9)
            emit(
                rank,
                kind="verify",
                l2_before=l2_before,
                l2_after=post_verify_l2,
                drift_p=drift,
            )

        post = []
        if rank in dst_row0:
            for step in range(STEPS_BEFORE, STEPS_BEFORE + STEPS_AFTER):
                adamw_step(new_params, new_exp_avgs, new_exp_avg_sqs, step)
                torch.cuda.synchronize()
                post.append(row_l2(new_params, dst_group))
        elif rank in set(ranks_for_stage(0)) - set(dst_row0):
            for step in range(STEPS_BEFORE, STEPS_BEFORE + STEPS_AFTER):
                adamw_step(new_params, new_exp_avgs, new_exp_avg_sqs, step)
                torch.cuda.synchronize()
        dist.barrier()

        ckpt_ms = disk_roundtrip(params, exp_avgs, exp_avg_sqs, ckpt_root, device)
        stage_bytes = NUM_LAYERS * H * W * STATES_PER_LAYER * 4
        total_bytes = stage_bytes * PP
        recovered_bytes = stage_bytes / TP
        if rank == report_rank:
            post_delta = post[0] - l2_before if post else 0.0
            continuity = post_delta / pre_delta if pre_delta else 0.0
            emit(rank, kind="trajectory", pre=pre, post=post, continuity=continuity)
            emit(
                rank,
                kind="timing",
                recover_ms=recover_ms,
                ckpt_ms=ckpt_ms,
                total_bytes=total_bytes,
                stage_bytes=stage_bytes,
                recovered_bytes=recovered_bytes,
                effective_gbps=(recovered_bytes / 1e9) / (recover_ms / 1000),
                failed_rank=failed,
                donor_rank=donor,
                spare_rank=spare,
                source_ranks=list(range(source_size)),
            )
            qprint(
                f"  recovery {recover_ms:.2f} ms; disk {ckpt_ms:.2f} ms; "
                f"drift={drift:.2e}; continuity={continuity:.4f}",
                flush=True,
            )

        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(2)


def main():
    init_file = tempfile.NamedTemporaryFile(delete=False).name
    os.unlink(init_file)
    ckpt_root = tempfile.mkdtemp(prefix="fluidft_arrangement_ckpt_")
    Path(ckpt_root).rmdir()
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(target=worker, args=(rank, WORLD, init_file, ckpt_root))
        for rank in range(WORLD)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=300)
        if proc.is_alive():
            print("WARN rank still alive, terminating", flush=True)
            proc.terminate()
    codes = [proc.exitcode for proc in procs]
    print(f"\nworker exit codes: {codes}", flush=True)
    sys.exit(0 if all(code == 0 for code in codes) else 1)


if __name__ == "__main__":
    main()
