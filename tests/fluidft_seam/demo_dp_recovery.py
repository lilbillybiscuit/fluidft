"""DP-aware live recovery demo.

This is the counterpart to ``demo_live_recovery.py`` for the case the user
asked about: at least two data-parallel replicas.

Topology:
    source mesh:      DP x TP = [[0, 1, 2], [3, 4, 5]]
    destination mesh: DP x TP = [[0, 1, 6], [3, 4, 5]]

Rank 2 is treated as the failed rank, rank 6 is the hot spare, and rank 5 is
the DP-peer donor for the same logical TP shard. Placement is
``(Replicate(), Shard(1))``, so rank 5 holds bit-identical local AdamW state
for the shard rank 2 used to own.

Two modes:
    FLUIDFT_DP_MODE=dp-peer
        Hard-failure path. Rank 2 does not participate in recovery. Rank 5
        broadcasts its local shard state directly to rank 6.

    FLUIDFT_DP_MODE=generic-batched
        Generic FluidFT cross-mesh path. This still uses rank 2 and materializes
        full tensors before the bridge broadcast, so it is a controlled-failover
        baseline rather than a true hard-failure path.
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
from torch.distributed.tensor.placement_types import Replicate

import torch.distributed._fluidft as ft


WORLD = 8
DP = 2
TP = 3
FAILED_RANK = 2
DONOR_RANK = 5
SPARE_RANK = 6
SRC_RANKS_2D = [[0, 1, 2], [3, 4, 5]]
DST_RANKS_2D = [[0, 1, 6], [3, 4, 5]]
SRC_FLAT = [r for row in SRC_RANKS_2D for r in row]
DST_FLAT = [r for row in DST_RANKS_2D for r in row]

NUM_LAYERS = int(os.environ.get("FLUIDFT_NUM_LAYERS", "16"))
H = int(os.environ.get("FLUIDFT_H", "4096"))
W = int(os.environ.get("FLUIDFT_W", "3072"))
STATES_PER_LAYER = 3
STEPS_BEFORE = int(os.environ.get("FLUIDFT_STEPS_BEFORE", "3"))
STEPS_AFTER = int(os.environ.get("FLUIDFT_STEPS_AFTER", "3"))
MODE = os.environ.get("FLUIDFT_DP_MODE", "dp-peer")
RESULTS = os.environ.get("FLUIDFT_RESULTS", "/tmp/fluidft_demo_dp_recovery.jsonl")
TAG = os.environ.get("FLUIDFT_TAG", MODE)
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
        "mode": MODE,
        "dp": DP,
        "tp": TP,
        "num_layers": NUM_LAYERS,
        "H": H,
        "W": W,
        **fields,
    }
    with open(RESULTS, "a") as f:
        f.write(json.dumps(rec) + "\n")


def make_mesh(ranks_2d):
    return DeviceMesh("cuda", torch.tensor(ranks_2d, dtype=torch.int))


def coord_in(mesh):
    rank = dist.get_rank()
    flat = mesh.mesh.flatten().tolist()
    if rank not in flat:
        return None
    idx = flat.index(rank)
    coord = []
    for size in reversed(list(mesh.mesh.shape)):
        coord.append(idx % size)
        idx //= size
    return tuple(reversed(coord))


def local_from_seed(global_shape, mesh, placements, device, seed):
    coord = coord_in(mesh)
    if coord is None:
        return torch.empty(0, dtype=torch.float32, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    full = torch.randn(global_shape, generator=gen, device=device)
    local = full
    for mesh_dim, placement in enumerate(placements):
        if isinstance(placement, Shard):
            chunks = placement._split_tensor(
                local,
                mesh.size(mesh_dim=mesh_dim),
                with_padding=False,
                contiguous=False,
            )[0]
            local = chunks[coord[mesh_dim]].contiguous()
    del full
    return local


def dtensor_from_local(local, mesh, placements, global_shape):
    return DTensor.from_local(
        local,
        device_mesh=mesh,
        placements=placements,
        run_check=False,
        shape=torch.Size(global_shape),
        stride=(global_shape[1], 1),
    )


def make_param_dtensor(global_shape, mesh, placements, device, seed):
    local = local_from_seed(global_shape, mesh, placements, device, seed)
    return dtensor_from_local(local, mesh, placements, global_shape)


def make_empty_dtensor(mesh, placements, global_shape, device):
    return dtensor_from_local(
        torch.empty(0, dtype=torch.float32, device=device),
        mesh,
        placements,
        global_shape,
    )


def adamw_step(params, exp_avgs, exp_avg_sqs, step):
    t = step + 1
    bc1 = 1 - BETA1 ** t
    bc2 = 1 - BETA2 ** t
    for i, (p, m, v) in enumerate(zip(params, exp_avgs, exp_avg_sqs)):
        p_local = p.to_local()
        if p_local.numel() == 0:
            continue
        m_local = m.to_local()
        v_local = v.to_local()
        gen = torch.Generator(device=p_local.device).manual_seed(
            1000 + i * 31 + step
        )
        grad = torch.randn(
            p_local.shape,
            generator=gen,
            device=p_local.device,
            dtype=p_local.dtype,
        )
        p_local.mul_(1 - LR * WD)
        m_local.mul_(BETA1).add_(grad, alpha=1 - BETA1)
        v_local.mul_(BETA2).addcmul_(grad, grad, value=1 - BETA2)
        m_hat = m_local / bc1
        v_hat = v_local / bc2
        p_local.addcdiv_(m_hat, v_hat.sqrt().add_(EPS), value=-LR)


def row_l2(params, row_group):
    local_sq = 0.0
    for p in params:
        local = p.to_local()
        if local.numel() > 0:
            local_sq += local.float().pow(2).sum().item()
    t = torch.tensor([local_sq], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.SUM, group=row_group)
    return float(t.item()) ** 0.5


def pack_tensors(dtensors, device):
    locals_ = [dt.to_local() for dt in dtensors]
    numels = [int(t.numel()) for t in locals_]
    offsets = [0]
    for n in numels:
        offsets.append(offsets[-1] + n)
    buf = torch.empty(offsets[-1], dtype=torch.float32, device=device)
    for i, local in enumerate(locals_):
        if local.numel() > 0:
            buf[offsets[i] : offsets[i + 1]].copy_(local.reshape(-1))
    return buf, numels, offsets, tuple(locals_[0].shape)


def recover_from_dp_peer(all_src, dst_mesh, placements, global_shape, pair_group, device):
    local_shape = (H, W // TP)
    n_per = local_shape[0] * local_shape[1]
    total = len(all_src) * n_per
    rank = dist.get_rank()

    if rank == DONOR_RANK:
        buf, _, _, _ = pack_tensors(all_src, device)
    elif rank == SPARE_RANK:
        buf = torch.empty(total, dtype=torch.float32, device=device)
    else:
        buf = None

    if rank in (DONOR_RANK, SPARE_RANK):
        dist.broadcast(buf, src=DONOR_RANK, group=pair_group)

    out = []
    for i, src_dt in enumerate(all_src):
        if rank == SPARE_RANK:
            start = i * n_per
            local = buf[start : start + n_per].view(local_shape).contiguous()
        elif rank in DST_FLAT:
            local = src_dt.to_local().contiguous()
        else:
            local = torch.empty(0, dtype=torch.float32, device=device)
        out.append(dtensor_from_local(local, dst_mesh, placements, global_shape))
    return out


def recover_generic_batched(all_src, src_mesh, dst_mesh, placements, global_shape, bridge, device):
    if dist.get_rank() not in SRC_FLAT:
        all_src = [
            make_empty_dtensor(src_mesh, placements, global_shape, device)
            for _ in all_src
        ]
    ft.set_bridge_pg_provider(lambda: (bridge, 0))
    try:
        return ft.reshard_dtensors_batched(
            all_src, target_mesh=dst_mesh, target_placements=placements
        )
    finally:
        ft.clear_bridge_pg_provider()


def disk_roundtrip_ms(all_src, ckpt_root, device):
    """Save donor's local shards to disk and load them on the spare."""
    rank = dist.get_rank()
    root = Path(ckpt_root)
    if rank == DONOR_RANK:
        root.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        for i, dt in enumerate(all_src):
            torch.save(dt.to_local().cpu(), root / f"t_{i}.pt")
        write_ms = (time.perf_counter() - start) * 1000
    else:
        write_ms = 0.0
    dist.barrier()

    if rank == SPARE_RANK:
        start = time.perf_counter()
        for i in range(len(all_src)):
            x = torch.load(root / f"t_{i}.pt", map_location=device, weights_only=True)
            del x
        torch.cuda.synchronize()
        read_ms = (time.perf_counter() - start) * 1000
    else:
        read_ms = 0.0
    dist.barrier()

    if rank == DONOR_RANK:
        for path in root.glob("*.pt"):
            path.unlink()
        root.rmdir()
    t = torch.tensor([write_ms + read_ms], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def worker(rank, world, init_file, ckpt_root):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(29700 + (os.getppid() % 1000)))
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
        global_shape = (H, W)
        placements = (Replicate(), Shard(1))
        src_mesh = make_mesh(SRC_RANKS_2D)
        dst_mesh = make_mesh(DST_RANKS_2D)
        src_row0 = dist.new_group(ranks=[0, 1, 2], backend="nccl")
        dst_row0 = dist.new_group(ranks=[0, 1, 6], backend="nccl")
        pair_group = dist.new_group(ranks=[DONOR_RANK, SPARE_RANK], backend="nccl")
        bridge = dist.new_group(ranks=sorted(set(SRC_FLAT) | set(DST_FLAT)), backend="nccl")

        params, exp_avgs, exp_avg_sqs = [], [], []
        if rank in SRC_FLAT:
            for i in range(NUM_LAYERS):
                p = make_param_dtensor(global_shape, src_mesh, placements, device, 42 + i)
                m = dtensor_from_local(
                    torch.zeros_like(p.to_local()), src_mesh, placements, global_shape
                )
                v = dtensor_from_local(
                    torch.zeros_like(p.to_local()), src_mesh, placements, global_shape
                )
                params.append(p)
                exp_avgs.append(m)
                exp_avg_sqs.append(v)
        else:
            params = [
                make_empty_dtensor(src_mesh, placements, global_shape, device)
                for _ in range(NUM_LAYERS)
            ]
            exp_avgs = [
                make_empty_dtensor(src_mesh, placements, global_shape, device)
                for _ in range(NUM_LAYERS)
            ]
            exp_avg_sqs = [
                make_empty_dtensor(src_mesh, placements, global_shape, device)
                for _ in range(NUM_LAYERS)
            ]

        if rank == 0:
            total_bytes = H * W * 4 * NUM_LAYERS * STATES_PER_LAYER
            qprint(
                f"\n=== DP=2 x TP=3 recovery ({MODE}) ===\n"
                f"  src mesh: {SRC_RANKS_2D}\n"
                f"  dst mesh: {DST_RANKS_2D}\n"
                f"  failed rank: {FAILED_RANK}; spare: {SPARE_RANK}; "
                f"DP-peer donor: {DONOR_RANK}\n"
                f"  placement: (Replicate(), Shard(1))\n"
                f"  total AdamW state: {total_bytes / 1e9:.2f} GB; "
                f"spare-local state: {total_bytes / (DP * TP) / 1e9:.2f} GB\n",
                flush=True,
            )
        dist.barrier()

        pre = []
        if rank in [0, 1, 2]:
            for step in range(STEPS_BEFORE):
                adamw_step(params, exp_avgs, exp_avg_sqs, step)
                torch.cuda.synchronize()
                l2 = row_l2(params, src_row0)
                pre.append(l2)
                if rank == 0:
                    qprint(f"[step {step:2d}] row0 |W|2 = {l2:.4f}", flush=True)
        elif rank in [3, 4, 5]:
            for step in range(STEPS_BEFORE):
                adamw_step(params, exp_avgs, exp_avg_sqs, step)
                torch.cuda.synchronize()
        dist.barrier()
        l2_before = pre[-1] if rank == 0 else 0.0

        # Warm the groups used by each path.
        warm = torch.zeros(1, device=device)
        if rank in (DONOR_RANK, SPARE_RANK):
            dist.broadcast(warm, src=DONOR_RANK, group=pair_group)
        if rank in (set(SRC_FLAT) | set(DST_FLAT)):
            dist.all_reduce(warm, group=bridge)
        dist.barrier()

        all_src = list(params) + list(exp_avgs) + list(exp_avg_sqs)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if MODE == "dp-peer":
            all_new = recover_from_dp_peer(
                all_src, dst_mesh, placements, global_shape, pair_group, device
            )
        elif MODE == "generic-batched":
            all_new = recover_generic_batched(
                all_src, src_mesh, dst_mesh, placements, global_shape, bridge, device
            )
        else:
            raise ValueError(f"unknown FLUIDFT_DP_MODE={MODE!r}")
        torch.cuda.synchronize()
        local_recover_ms = (time.perf_counter() - t0) * 1000
        recover_t = torch.tensor([local_recover_ms], device=device)
        dist.all_reduce(recover_t, op=dist.ReduceOp.MAX)
        recover_ms = float(recover_t.item())

        n = NUM_LAYERS
        new_params = all_new[:n]
        new_exp_avgs = all_new[n : 2 * n]
        new_exp_avg_sqs = all_new[2 * n : 3 * n]
        dist.barrier()

        post_verify_l2 = 0.0
        if rank in [0, 1, 6]:
            post_verify_l2 = row_l2(new_params, dst_row0)
        if rank == 0:
            drift = abs(post_verify_l2 - l2_before) / max(l2_before, 1e-9)
            emit(
                rank,
                kind="verify",
                l2_before=l2_before,
                l2_after=post_verify_l2,
                drift_p=drift,
            )
            qprint(
                f"[after recovery] row0 |W|2 = {post_verify_l2:.4f}; "
                f"drift={drift * 100:.8f}%",
                flush=True,
            )
        dist.barrier()

        post = []
        if rank in [0, 1, 6]:
            for step in range(STEPS_BEFORE, STEPS_BEFORE + STEPS_AFTER):
                adamw_step(new_params, new_exp_avgs, new_exp_avg_sqs, step)
                torch.cuda.synchronize()
                l2 = row_l2(new_params, dst_row0)
                post.append(l2)
                if rank == 0:
                    qprint(f"[step {step:2d}] row0 |W|2 = {l2:.4f}", flush=True)
        elif rank in [3, 4, 5]:
            for step in range(STEPS_BEFORE, STEPS_BEFORE + STEPS_AFTER):
                adamw_step(new_params, new_exp_avgs, new_exp_avg_sqs, step)
                torch.cuda.synchronize()
        dist.barrier()

        ckpt_ms = disk_roundtrip_ms(all_src, ckpt_root, device)
        total_bytes = H * W * 4 * NUM_LAYERS * STATES_PER_LAYER
        # Placement is (Replicate(), Shard(1)): each DP replica has a full
        # logical copy of the model state, sharded only across the TP axis.
        spare_bytes = total_bytes / TP

        if rank == 0:
            pre_delta = pre[-1] - pre[-2] if len(pre) >= 2 else 0.0
            post_delta = post[0] - l2_before if post else 0.0
            ratio = post_delta / pre_delta if pre_delta else 0.0
            emit(rank, kind="trajectory", pre=pre, post=post, continuity_ratio=ratio)
            emit(
                rank,
                kind="timing",
                recover_ms=recover_ms,
                ckpt_ms=ckpt_ms,
                total_bytes=total_bytes,
                spare_bytes=spare_bytes,
                effective_gbps=spare_bytes / (recover_ms / 1000) / 1e9,
                ckpt_gbps=spare_bytes / (ckpt_ms / 1000) / 1e9 if ckpt_ms else 0.0,
            )
            qprint(
                f"\n=== TIMING ({MODE}) ===\n"
                f"  DP-peer/logical-shard bytes: {spare_bytes / 1e9:.2f} GB\n"
                f"  recovery: {recover_ms:.2f} ms "
                f"({spare_bytes / (recover_ms / 1000) / 1e9:.1f} GB/s)\n"
                f"  local-shard disk roundtrip: {ckpt_ms:.2f} ms\n"
                f"  speedup vs disk: {ckpt_ms / recover_ms:.1f}x\n"
                f"  continuity ratio: {ratio:.6f}",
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
    ckpt_root = tempfile.mkdtemp(prefix="fluidft_dp_ckpt_")
    Path(ckpt_root).rmdir()
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(target=worker, args=(r, WORLD, init_file, ckpt_root))
        for r in range(WORLD)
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
