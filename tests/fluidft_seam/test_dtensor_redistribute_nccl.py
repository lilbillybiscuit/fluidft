"""GPU+NCCL variant of the cross-mesh DTensor.redistribute test.

Uses 8 H200 GPUs (the only "spare" rank we have for the GROW/SWAP cases is
necessarily inside the same world, so we use world=8 and treat rank 7 as
the spare). For the 2D DP=2 x TP=4 case this exactly mirrors
``liverecovery.md`` Case A on real hardware.

Run with:
    /home/bq/projects/csproj/pytorch-fluidft/.venv/bin/python \\
        test_fluidft/test_dtensor_redistribute_nccl.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import traceback

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.tensor import DeviceMesh, DTensor, Shard
from torch.distributed.tensor.placement_types import Replicate

import torch.distributed._fluidft as ft


WORLD = 8
RESULTS_FILE = "/tmp/fluidft_redistribute_nccl_results.jsonl"
GLOBAL_1D = torch.arange(40, dtype=torch.float32).reshape(20, 2)
GLOBAL_2D = torch.arange(64, dtype=torch.float32).reshape(8, 8)


def _emit(rank, case, **fields):
    rec = {"rank": rank, "case": case, **fields}
    with open(RESULTS_FILE, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _make_mesh(ranks):
    return DeviceMesh("cuda", torch.tensor(ranks, dtype=torch.int))


def _make_2d_mesh(ranks_2d):
    return DeviceMesh("cuda", torch.tensor(ranks_2d, dtype=torch.int))


def _local_shard_from_global(g, mesh, placements, device):
    me = dist.get_rank()
    flat = mesh.mesh.flatten().tolist()
    if me not in flat:
        return torch.empty(0, dtype=g.dtype, device=device)
    flat_idx = flat.index(me)
    coord = []
    shape = list(mesh.mesh.shape)
    for s in reversed(shape):
        coord.append(flat_idx % s)
        flat_idx //= s
    coord = list(reversed(coord))
    out = g.to(device)
    for dim_idx, p in enumerate(placements):
        if isinstance(p, Shard):
            chunks = p._split_tensor(out, mesh.size(mesh_dim=dim_idx),
                                     with_padding=False, contiguous=False)[0]
            out = chunks[coord[dim_idx]].contiguous()
    return out


def _make_dtensor(g, mesh, placements, device):
    local = _local_shard_from_global(g, mesh, placements, device)
    return DTensor.from_local(
        local, device_mesh=mesh, placements=placements, run_check=False,
        shape=g.shape, stride=g.stride(),
    )


def _check(rank, case, actual, expected_local):
    a_t = actual.to_local() if isinstance(actual, DTensor) else actual
    a_cpu = a_t.cpu()
    e_cpu = expected_local.cpu()
    if a_cpu.numel() == 0 and e_cpu.numel() == 0:
        ok, msg = True, "empty=ok"
    elif a_cpu.shape != e_cpu.shape:
        ok, msg = False, f"shape {tuple(a_cpu.shape)} != {tuple(e_cpu.shape)}"
    elif not torch.equal(a_cpu, e_cpu):
        ok, msg = False, "value mismatch"
    else:
        ok, msg = True, f"shape={tuple(a_cpu.shape)}"
    _emit(rank, case, ok=ok, msg=msg)
    print(f"[rank {rank}] {case}: {'OK' if ok else 'FAIL'} {msg}", flush=True)
    return ok


def case_shrink(rank, device):
    src = _make_mesh([0, 1, 2, 3])
    dst = _make_mesh([0, 1, 2])
    p = (Shard(0),)
    dt = _make_dtensor(GLOBAL_1D, src, p, device)
    out = dt.redistribute(device_mesh=dst, placements=p)
    expected = _local_shard_from_global(GLOBAL_1D, dst, p, device)
    return _check(rank, "SHRINK", out, expected)


def case_grow(rank, device):
    src_r, dst_r = [0, 1, 2, 3], [0, 1, 2, 3, 4]
    src, dst = _make_mesh(src_r), _make_mesh(dst_r)
    p = (Shard(0),)
    bridge = dist.new_group(ranks=sorted(set(src_r) | set(dst_r)),
                            backend="nccl")
    ft.set_bridge_pg_provider(lambda: (bridge, 0))
    try:
        dt = _make_dtensor(GLOBAL_1D, src, p, device)
        out = dt.redistribute(device_mesh=dst, placements=p)
        expected = _local_shard_from_global(GLOBAL_1D, dst, p, device)
        return _check(rank, "GROW", out, expected)
    finally:
        ft.clear_bridge_pg_provider()


def case_swap(rank, device):
    src_r, dst_r = [0, 1, 2, 3], [0, 1, 2, 4]  # rank 3 dies, rank 4 spare
    src, dst = _make_mesh(src_r), _make_mesh(dst_r)
    p = (Shard(0),)
    bridge = dist.new_group(ranks=sorted(set(src_r) | set(dst_r)),
                            backend="nccl")
    ft.set_bridge_pg_provider(lambda: (bridge, 0))
    try:
        dt = _make_dtensor(GLOBAL_1D, src, p, device)
        out = dt.redistribute(device_mesh=dst, placements=p)
        expected = _local_shard_from_global(GLOBAL_1D, dst, p, device)
        return _check(rank, "SWAP", out, expected)
    finally:
        ft.clear_bridge_pg_provider()


def case_2d_dp_tp_swap(rank, device):
    """liverecovery.md Case A on real hardware. DP=2 x TP=4 = 8 ranks (uses
    every GPU). Rank R1.T2 (global rank 6) fails; rank 7 takes its slot
    (so R1.T3 effectively migrates to use spare GPU). This is a
    same-shape repair that requires bridge-PG broadcast."""
    src = _make_2d_mesh([[0, 1, 2, 3], [4, 5, 6, 7]])
    # pretend rank 6 failed; spare = rank 7 takes its place. We don't really
    # have a 9th GPU, so the "spare" reuses rank 7. dst keeps row 1 = [4,5,7,?]
    # — but we need 4 columns. To keep this realistic with world=8, swap
    # ranks 6 and 7 in the second row. (In real Case A you'd have 9 ranks.)
    dst = _make_2d_mesh([[0, 1, 2, 3], [4, 5, 7, 6]])
    p = (Replicate(), Shard(1))
    src_flat = [0, 1, 2, 3, 4, 5, 6, 7]
    dst_flat = [0, 1, 2, 3, 4, 5, 7, 6]
    bridge = dist.new_group(ranks=sorted(set(src_flat) | set(dst_flat)),
                            backend="nccl")
    ft.set_bridge_pg_provider(lambda: (bridge, 0))
    try:
        dt = _make_dtensor(GLOBAL_2D, src, p, device)
        out = dt.redistribute(device_mesh=dst, placements=p)
        expected = _local_shard_from_global(GLOBAL_2D, dst, p, device)
        return _check(rank, "2D_DP_TP_SWAP", out, expected)
    finally:
        ft.clear_bridge_pg_provider()


def worker(rank, world, init_file):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29501")
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{init_file}",
        world_size=world,
        rank=rank,
        device_id=device,
    )
    results = []
    for fn in (case_shrink, case_grow, case_swap, case_2d_dp_tp_swap):
        try:
            results.append(fn(rank, device))
        except Exception:
            _emit(rank, fn.__name__, ok=False, msg=traceback.format_exc())
            print(f"[rank {rank}] EXCEPTION in {fn.__name__}:", flush=True)
            traceback.print_exc()
            results.append(False)
        dist.barrier()
    # Bypass NCCL's slow shutdown — we know all collectives completed.
    os._exit(0 if all(results) else 2)


def main():
    if os.path.exists(RESULTS_FILE):
        os.unlink(RESULTS_FILE)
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
            print(f"WARN: rank still alive after 240s, terminating")
            p.terminate()
    codes = [p.exitcode for p in procs]
    print(f"\nworker exit codes: {codes}")

    by_case = {}
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE) as f:
            for line in f:
                rec = json.loads(line)
                by_case.setdefault(rec["case"], []).append(rec)
    print("\n=== summary ===")
    for case, records in sorted(by_case.items()):
        oks = sum(1 for r in records if r["ok"])
        print(f"  {case}: {oks}/{len(records)} ranks OK")
    sys.exit(0 if all(c == 0 for c in codes) else 1)


if __name__ == "__main__":
    main()
