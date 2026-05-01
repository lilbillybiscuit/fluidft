"""End-to-end test of FluidFT cross-mesh DTensor.redistribute().

Run with:
    /home/bq/projects/csproj/pytorch-fluidft/.venv/bin/python \
        test_fluidft/test_dtensor_redistribute_real.py

Exercises the real seam (not the inlined algorithm) by constructing
DTensors on a source mesh and calling ``.redistribute(device_mesh=dst,
placements=...)`` where ``dst`` is a *different* DeviceMesh that may have:

  - fewer ranks (SHRINK / Case B precursor)
  - more ranks (GROW)
  - the same size but a different rank set (SWAP / liverecovery.md Case A)

For SWAP/GROW we register a bridge-PG provider via the new public API
``torch.distributed._fluidft.set_bridge_pg_provider``.

Uses gloo for portability. Each rank writes a JSON line to
``/tmp/fluidft_redistribute_results.jsonl`` so the launcher can verify
correctness without trusting print interleaving.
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


WORLD = 9
RESULTS_FILE = "/tmp/fluidft_redistribute_results.jsonl"
GLOBAL_1D = torch.arange(40, dtype=torch.float32).reshape(20, 2)
GLOBAL_2D = torch.arange(64, dtype=torch.float32).reshape(8, 8)


def _emit(rank, case, **fields):
    rec = {"rank": rank, "case": case, **fields}
    with open(RESULTS_FILE, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _make_mesh(ranks):
    return DeviceMesh("cpu", torch.tensor(ranks, dtype=torch.int))


def _make_2d_mesh(ranks_2d):
    return DeviceMesh("cpu", torch.tensor(ranks_2d, dtype=torch.int))


def _local_shard_from_global(g, mesh, placements):
    """Pretend we have ``g`` distributed and return what *this rank* would
    locally hold under ``placements`` on ``mesh`` (or empty if not in mesh)."""
    me = dist.get_rank()
    flat = mesh.mesh.flatten().tolist()
    if me not in flat:
        return torch.empty(0, dtype=g.dtype)
    flat_idx = flat.index(me)
    coord = []
    shape = list(mesh.mesh.shape)
    for s in reversed(shape):
        coord.append(flat_idx % s)
        flat_idx //= s
    coord = list(reversed(coord))

    out = g
    for dim_idx, p in enumerate(placements):
        if isinstance(p, Shard):
            chunks = p._split_tensor(out, mesh.size(mesh_dim=dim_idx),
                                     with_padding=False, contiguous=False)[0]
            out = chunks[coord[dim_idx]].contiguous()
    return out


def _make_dtensor(g, mesh, placements):
    local = _local_shard_from_global(g, mesh, placements)
    return DTensor.from_local(
        local, device_mesh=mesh, placements=placements, run_check=False,
        shape=g.shape, stride=g.stride(),
    )


def _expected_local(g, mesh, placements):
    return _local_shard_from_global(g, mesh, placements)


def _check(rank, case, actual, expected):
    a_t = actual.to_local() if isinstance(actual, DTensor) else actual
    if a_t.numel() == 0 and expected.numel() == 0:
        ok, msg = True, "empty=ok"
    elif a_t.shape != expected.shape:
        ok, msg = False, f"shape {tuple(a_t.shape)} != {tuple(expected.shape)}"
    elif not torch.equal(a_t, expected):
        ok, msg = False, "value mismatch"
    else:
        ok, msg = True, f"shape={tuple(a_t.shape)}"
    _emit(rank, case, ok=ok, msg=msg)
    print(f"[rank {rank}] {case}: {'OK' if ok else 'FAIL'} {msg}", flush=True)
    return ok


def case_shrink(rank):
    src = _make_mesh([0, 1, 2, 3])
    dst = _make_mesh([0, 1, 2])
    placements = (Shard(0),)
    dt = _make_dtensor(GLOBAL_1D, src, placements)
    out = dt.redistribute(device_mesh=dst, placements=placements)
    expected = _expected_local(GLOBAL_1D, dst, placements)
    return _check(rank, "SHRINK", out, expected)


def case_grow(rank):
    src_ranks = [0, 1, 2, 3]
    dst_ranks = [0, 1, 2, 3, 4]
    src = _make_mesh(src_ranks)
    dst = _make_mesh(dst_ranks)
    placements = (Shard(0),)
    bridge = dist.new_group(ranks=sorted(set(src_ranks) | set(dst_ranks)),
                            backend="gloo")
    ft.set_bridge_pg_provider(lambda: (bridge, 0))
    try:
        dt = _make_dtensor(GLOBAL_1D, src, placements)
        out = dt.redistribute(device_mesh=dst, placements=placements)
        expected = _expected_local(GLOBAL_1D, dst, placements)
        return _check(rank, "GROW", out, expected)
    finally:
        ft.clear_bridge_pg_provider()


def case_swap(rank):
    src_ranks = [0, 1, 2, 3]
    dst_ranks = [0, 1, 2, 4]
    src = _make_mesh(src_ranks)
    dst = _make_mesh(dst_ranks)
    placements = (Shard(0),)
    bridge = dist.new_group(ranks=sorted(set(src_ranks) | set(dst_ranks)),
                            backend="gloo")
    ft.set_bridge_pg_provider(lambda: (bridge, 0))
    try:
        dt = _make_dtensor(GLOBAL_1D, src, placements)
        out = dt.redistribute(device_mesh=dst, placements=placements)
        expected = _expected_local(GLOBAL_1D, dst, placements)
        return _check(rank, "SWAP", out, expected)
    finally:
        ft.clear_bridge_pg_provider()


def case_2d_tp_swap(rank):
    src = _make_2d_mesh([[0, 1, 2, 3], [4, 5, 6, 7]])
    dst = _make_2d_mesh([[0, 1, 2, 3], [4, 5, 8, 7]])
    placements = (Replicate(), Shard(1))
    src_flat = [0, 1, 2, 3, 4, 5, 6, 7]
    dst_flat = [0, 1, 2, 3, 4, 5, 8, 7]
    bridge = dist.new_group(ranks=sorted(set(src_flat) | set(dst_flat)),
                            backend="gloo")
    ft.set_bridge_pg_provider(lambda: (bridge, 0))
    try:
        dt = _make_dtensor(GLOBAL_2D, src, placements)
        out = dt.redistribute(device_mesh=dst, placements=placements)
        expected = _expected_local(GLOBAL_2D, dst, placements)
        return _check(rank, "2D_TP_SWAP", out, expected)
    finally:
        ft.clear_bridge_pg_provider()


def worker(rank, world, init_file):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "0"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        world_size=world,
        rank=rank,
    )
    try:
        results = []
        for fn in (case_shrink, case_grow, case_swap, case_2d_tp_swap):
            try:
                results.append(fn(rank))
            except Exception:
                _emit(rank, fn.__name__, ok=False, msg=traceback.format_exc())
                print(f"[rank {rank}] EXCEPTION in {fn.__name__}:", flush=True)
                traceback.print_exc()
                results.append(False)
            dist.barrier()
        sys.exit(0 if all(results) else 2)
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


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
        p.join(timeout=180)
        if p.is_alive():
            print(f"WARN: rank still alive after 180s, terminating")
            p.terminate()
    codes = [p.exitcode for p in procs]
    print(f"\nworker exit codes: {codes}")

    print("\n=== summary ===")
    by_case = {}
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE) as f:
            for line in f:
                rec = json.loads(line)
                by_case.setdefault(rec["case"], []).append(rec)
    for case, records in sorted(by_case.items()):
        oks = sum(1 for r in records if r["ok"])
        print(f"  {case}: {oks}/{len(records)} ranks OK")

    sys.exit(0 if all(c == 0 for c in codes) else 1)


if __name__ == "__main__":
    main()
