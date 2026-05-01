"""Validate the cross-mesh / online-resharding algorithm used by the FluidFT
extension to ``redistribute_local_tensor``.

We can't import the FluidFT-built torch on this machine, so this test
inlines the same algorithm (verbatim copy of the helpers from
``torch/distributed/tensor/_redistribute.py``'s ``_fluidft_*`` block) and
runs it against three multi-process scenarios:

    1. SAME-SIZE swap   src=[0,1,2,3], dst=[0,1,2,4]   (rank 4 = spare)
    2. GROW             src=[0,1,2,3], dst=[0,1,2,3,4] (add a spare)
    3. SHRINK           src=[0,1,2,3], dst=[0,1,2]     (a rank failed)

For each, we shard a known global tensor along dim 0 with Shard(0)
placement on a 1-D mesh, redistribute to the destination mesh (also
Shard(0)), and assert each surviving / destination rank holds the
arithmetically correct slice of the original.

Run with:
    LD_LIBRARY_PATH=/home/linuxbrew/.linuxbrew/lib/gcc/current \
      python3.12 test_fluidft/test_cross_mesh_redistribute.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import traceback

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.multiprocessing as mp
from torch.distributed.tensor import DeviceMesh, Shard
from torch.distributed.tensor.placement_types import Partial


# ---------------------------------------------------------------------------
# Inlined seam (copy of fluidft additions in torch/distributed/tensor/
#   _redistribute.py). Kept self-contained so we can validate the algorithm
# against stock torch 2.5.x without needing a rebuilt FluidFT torch.
# ---------------------------------------------------------------------------

_BRIDGE_PROVIDER = None


def set_bridge_pg_provider(fn):
    global _BRIDGE_PROVIDER
    _BRIDGE_PROVIDER = fn


def _mesh_ranks(mesh):
    return [int(r) for r in mesh.mesh.flatten().tolist()]


def _is_in(mesh):
    return dist.get_rank() in _mesh_ranks(mesh)


def _coord_in(mesh):
    me = dist.get_rank()
    flat = _mesh_ranks(mesh)
    if me not in flat:
        return None
    idx = flat.index(me)
    coord = []
    shape = list(mesh.mesh.shape)
    for s in reversed(shape):
        coord.append(idx % s)
        idx //= s
    return tuple(reversed(coord))


def _materialize_full(local_tensor, mesh, placements):
    full = local_tensor
    for dim_idx, placement in enumerate(placements):
        if isinstance(placement, Partial):
            full = funcol.all_reduce(
                full, reduceOp=placement.reduce_op, group=(mesh, dim_idx)
            )
        elif isinstance(placement, Shard):
            if mesh.size(mesh_dim=dim_idx) > 1:
                full = funcol.all_gather_tensor(
                    full, gather_dim=placement.dim, group=(mesh, dim_idx)
                )
    if hasattr(full, "wait"):
        full = full.wait()
    return full.contiguous()


def _slice_for(full, mesh, placements):
    coord = _coord_in(mesh)
    if coord is None:
        return torch.empty(0, dtype=full.dtype, device=full.device)
    out = full
    for dim_idx, placement in enumerate(placements):
        if isinstance(placement, Shard):
            chunks = placement._split_tensor(
                out, mesh.size(mesh_dim=dim_idx),
                with_padding=False, contiguous=False,
            )[0]
            out = chunks[coord[dim_idx]].contiguous()
    return out


def cross_mesh_redistribute(
    local_tensor, src_mesh, src_placements, dst_mesh, dst_placements,
    *, global_shape, dtype,
):
    src_ranks = set(_mesh_ranks(src_mesh))
    dst_ranks = set(_mesh_ranks(dst_mesh))

    in_src = _is_in(src_mesh)
    in_dst = _is_in(dst_mesh)

    if dst_ranks.issubset(src_ranks):
        # Pure shrink or same-set: every dst rank can locally
        # all-gather on the src mesh, then slice. Ranks in src-only
        # still participate in the gather, then return empty.
        if in_src:
            full = _materialize_full(local_tensor, src_mesh, src_placements)
        else:
            return torch.empty(0, dtype=dtype, device=local_tensor.device)
        if not in_dst:
            return torch.empty(0, dtype=dtype, device=local_tensor.device)
        return _slice_for(full, dst_mesh, dst_placements)

    # Grow / swap: at least one dst rank is not in src. Use bridge PG.
    provider = _BRIDGE_PROVIDER
    if provider is None:
        raise RuntimeError("bridge PG provider not registered")
    bridge_pg, publisher = provider()

    if in_src:
        full = _materialize_full(local_tensor, src_mesh, src_placements)
    else:
        full = torch.empty(global_shape, dtype=dtype, device=local_tensor.device)

    if in_src or in_dst:
        dist.broadcast(full, src=publisher, group=bridge_pg)

    if not in_dst:
        return torch.empty(0, dtype=dtype, device=local_tensor.device)
    return _slice_for(full, dst_mesh, dst_placements)


# ---------------------------------------------------------------------------
# Test driver
# ---------------------------------------------------------------------------

WORLD = 9
GLOBAL = torch.arange(40, dtype=torch.float32).reshape(20, 2)  # [20, 2]
GLOBAL_2D = torch.arange(64, dtype=torch.float32).reshape(8, 8)  # [8, 8]


def _build_mesh(rank, ranks):
    """Build a DeviceMesh from a list of global ranks. All ranks in the world
    must call this with the same ``ranks`` list (PG creation is collective)."""
    return DeviceMesh.from_group(
        dist.new_group(ranks=ranks, backend="gloo"),
        device_type="cpu",
        mesh=torch.tensor(ranks, dtype=torch.int),
    ) if False else _build_mesh_fallback(rank, ranks)


def _build_mesh_fallback(rank, ranks):
    # DeviceMesh constructor requires every process to call it. Use the
    # plain DeviceMesh API which internally calls new_group on every
    # subset-mesh axis.
    mesh = DeviceMesh("cpu", torch.tensor(ranks, dtype=torch.int))
    return mesh


def _local_shard(global_tensor, mesh, placements):
    coord = _coord_in(mesh)
    if coord is None:
        return torch.empty(0, dtype=global_tensor.dtype)
    out = global_tensor
    for dim_idx, p in enumerate(placements):
        if isinstance(p, Shard):
            chunks = p._split_tensor(out, mesh.size(mesh_dim=dim_idx),
                                     with_padding=False, contiguous=False)[0]
            out = chunks[coord[dim_idx]].contiguous()
    return out


def _check(actual, expected, name, rank):
    if actual.numel() == 0 and expected.numel() == 0:
        print(f"[rank {rank}] {name}: OK (empty as expected)")
        return True
    if actual.shape != expected.shape:
        print(f"[rank {rank}] {name}: FAIL shape {actual.shape} != {expected.shape}")
        return False
    if not torch.equal(actual, expected):
        print(f"[rank {rank}] {name}: FAIL value mismatch")
        print(f"   got:      {actual.flatten()[:8].tolist()}...")
        print(f"   expected: {expected.flatten()[:8].tolist()}...")
        return False
    print(f"[rank {rank}] {name}: OK shape={tuple(actual.shape)}")
    return True


def run_case_shrink(rank):
    src_ranks = [0, 1, 2, 3]
    dst_ranks = [0, 1, 2]
    src_mesh = _build_mesh_fallback(rank, src_ranks)
    dst_mesh = _build_mesh_fallback(rank, dst_ranks)
    placements = (Shard(0),)

    local = _local_shard(GLOBAL, src_mesh, placements)
    out = cross_mesh_redistribute(
        local, src_mesh, placements, dst_mesh, placements,
        global_shape=tuple(GLOBAL.shape), dtype=GLOBAL.dtype,
    )
    expected = _local_shard(GLOBAL, dst_mesh, placements)
    return _check(out, expected, "SHRINK", rank)


def run_case_grow(rank):
    src_ranks = [0, 1, 2, 3]
    dst_ranks = [0, 1, 2, 3, 4]
    src_mesh = _build_mesh_fallback(rank, src_ranks)
    dst_mesh = _build_mesh_fallback(rank, dst_ranks)
    placements = (Shard(0),)

    bridge = dist.new_group(ranks=sorted(set(src_ranks) | set(dst_ranks)),
                            backend="gloo")
    set_bridge_pg_provider(lambda: (bridge, 0))

    local = _local_shard(GLOBAL, src_mesh, placements)
    out = cross_mesh_redistribute(
        local, src_mesh, placements, dst_mesh, placements,
        global_shape=tuple(GLOBAL.shape), dtype=GLOBAL.dtype,
    )
    expected = _local_shard(GLOBAL, dst_mesh, placements)
    return _check(out, expected, "GROW", rank)


def run_case_swap(rank):
    src_ranks = [0, 1, 2, 3]
    dst_ranks = [0, 1, 2, 4]  # rank 3 failed, rank 4 is the spare
    src_mesh = _build_mesh_fallback(rank, src_ranks)
    dst_mesh = _build_mesh_fallback(rank, dst_ranks)
    placements = (Shard(0),)

    bridge = dist.new_group(ranks=sorted(set(src_ranks) | set(dst_ranks)),
                            backend="gloo")
    set_bridge_pg_provider(lambda: (bridge, 0))

    local = _local_shard(GLOBAL, src_mesh, placements)
    out = cross_mesh_redistribute(
        local, src_mesh, placements, dst_mesh, placements,
        global_shape=tuple(GLOBAL.shape), dtype=GLOBAL.dtype,
    )
    expected = _local_shard(GLOBAL, dst_mesh, placements)
    return _check(out, expected, "SWAP", rank)


def run_case_2d_tp_swap(rank):
    """liverecovery.md Case A: DP=2 x TP=4, rank R1.T2 (global rank 6) fails;
    spare (global rank 8) takes its slot. Source mesh = [[0,1,2,3],[4,5,6,7]],
    destination mesh = [[0,1,2,3],[4,5,8,7]]. Placement: Replicate on DP axis,
    Shard(1) on TP axis (column-parallel weight).
    """
    src_arr = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int)
    dst_arr = torch.tensor([[0, 1, 2, 3], [4, 5, 8, 7]], dtype=torch.int)
    src_mesh = DeviceMesh("cpu", src_arr)
    dst_mesh = DeviceMesh("cpu", dst_arr)

    from torch.distributed.tensor.placement_types import Replicate
    placements = (Replicate(), Shard(1))

    bridge = dist.new_group(
        ranks=sorted(set(_mesh_ranks(src_mesh)) | set(_mesh_ranks(dst_mesh))),
        backend="gloo",
    )
    set_bridge_pg_provider(lambda: (bridge, 0))

    local = _local_shard(GLOBAL_2D, src_mesh, placements)
    out = cross_mesh_redistribute(
        local, src_mesh, placements, dst_mesh, placements,
        global_shape=tuple(GLOBAL_2D.shape), dtype=GLOBAL_2D.dtype,
    )
    expected = _local_shard(GLOBAL_2D, dst_mesh, placements)
    return _check(out, expected, "2D-TP-SWAP", rank)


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
        results.append(run_case_shrink(rank))
        dist.barrier()
        results.append(run_case_grow(rank))
        dist.barrier()
        results.append(run_case_swap(rank))
        dist.barrier()
        results.append(run_case_2d_tp_swap(rank))
        dist.barrier()

        if rank == 0:
            ok = all(results)
            print(f"\n=== rank 0 verdict (own results): {'PASS' if ok else 'FAIL'} ===")
            sys.exit(0 if ok else 2)
        sys.exit(0 if all(results) else 2)
    except Exception:
        print(f"[rank {rank}] EXCEPTION:")
        traceback.print_exc()
        sys.exit(3)
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def main():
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
        p.join()
    codes = [p.exitcode for p in procs]
    print(f"\nworker exit codes: {codes}")
    sys.exit(0 if all(c == 0 for c in codes) else 1)


if __name__ == "__main__":
    main()
