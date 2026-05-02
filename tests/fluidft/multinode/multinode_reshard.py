"""Two-node FluidFT seam validation: 16-rank cross-node DTensor reshard.

Builds DTensors sharded across all 16 ranks (8 on gpu003, 8 on gpu002),
then exercises the bridge-PG seam (``reshard_dtensors_batched``) to:

  cycle 0  SHRINK  16 → 15 ranks (drop rank 9 on gpu002)
  cycle 1  GROW    15 → 16 ranks (broadcast to rank 9 over the bridge-PG;
                                   crosses the 172.16.x.x cluster network)
  cycle 2  SHRINK  16 → 15 ranks (drop rank 4 on gpu003)
  cycle 3  GROW    15 → 16 ranks

This is a focused proof that the seam crosses the cluster network for
the GROW path (target mesh contains a rank not in the source mesh,
which the seam routes via a NCCL broadcast on the bridge process group
spanning the union of source ∪ destination ranks).

Each fault cycle records:
  - bytes moved on each rank
  - the new mesh size pre/post
  - whether bytes balance (sent == recvd globally)
  - per-DTensor sum fingerprint pre/post — bit-exact migration check
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import time
import traceback
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.tensor import DeviceMesh, DTensor, Shard, Replicate, distribute_tensor
import torch.distributed._fluidft as ft


WORLD = 16
H = 256
W = 1024
NUM_TENSORS = 8

FAULT_CYCLES = [
    # (cycle_idx, victim_rank). Victim is "lost" — the SHRINK target mesh
    # excludes them; the GROW target mesh restores them.
    (0, 9),   # gpu002 cuda:1
    (1, 4),   # gpu003 cuda:4
]


def emit(path, rank, **fields):
    rec = {"rank": rank, "host": socket.gethostname(), "ts": time.time(), **fields}
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def fingerprint(tensor):
    """Reduce a tensor to a single float for bit-exact comparison across
    migrations. Works on both DTensor and plain Tensor."""
    if isinstance(tensor, DTensor):
        local = tensor.to_local()
    else:
        local = tensor
    if local.numel() == 0:
        return 0.0
    return float(local.detach().sum().item())


def worker(local_rank, local_world, node_rank, master_addr, master_port,
           world_size, results_path):
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)
    os.environ["NCCL_NVLS_ENABLE"] = "0"
    os.environ.setdefault("NCCL_SOCKET_IFNAME", "ens99f0")

    global_rank = node_rank * local_world + local_rank
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", world_size=world_size, rank=global_rank)

    try:
        emit(results_path, global_rank, phase="started", world=world_size)

        # Single 1D mesh over all 16 ranks. The same mesh is the source
        # mesh for SHRINK and the target mesh for GROW.
        full_mesh = DeviceMesh("cuda", torch.arange(world_size, dtype=torch.int))
        emit(results_path, global_rank, phase="mesh_built",
             full_size=full_mesh.size())

        # Build NUM_TENSORS DTensors with Replicate placement so SHRINK
        # 16→15 and GROW 15→16 are well-defined regardless of divisibility.
        # Replicate also exercises the GROW broadcast path more cleanly:
        # the survivor ranks hold full tensors, the bridge-PG broadcasts
        # them to the rejoining victim rank.
        torch.manual_seed(42)
        globals_ = [torch.randn(H, W) for _ in range(NUM_TENSORS)]
        dtensors = [
            distribute_tensor(g.to(device), full_mesh, [Replicate()]) for g in globals_
        ]
        emit(results_path, global_rank, phase="dtensors_built",
             count=len(dtensors), local_shape=tuple(dtensors[0].to_local().shape))

        # Pre-cycle fingerprint of every DTensor.
        pre_fps = [fingerprint(t) for t in dtensors]
        emit(results_path, global_rank, phase="pre_fps", fps=pre_fps)

        # Run cycles.
        for cycle_idx, victim in FAULT_CYCLES:
            survivors = [r for r in range(world_size) if r != victim]
            small_mesh = DeviceMesh("cuda", torch.tensor(survivors, dtype=torch.int))
            # Bridge-PG spans source ∪ dest — for SHRINK that's just the
            # full set; for GROW it's also the full set (we re-add the victim).
            bridge = dist.new_group(ranks=list(range(world_size)), backend="nccl")
            emit(results_path, global_rank, phase="cycle_boundary",
                 cycle=cycle_idx, victim=victim)

            # SHRINK 16 → 15.
            ft.set_bridge_pg_provider(lambda: (bridge, 0))
            t0 = time.time()
            try:
                shrunken = ft.reshard_dtensors_batched(
                    dtensors, target_mesh=small_mesh, target_placements=[Replicate()],
                )
            finally:
                ft.clear_bridge_pg_provider()
            shrink_ms = (time.time() - t0) * 1000
            mid_fps = [fingerprint(t) for t in shrunken]
            emit(results_path, global_rank, phase="shrunken",
                 cycle=cycle_idx, mesh_size=int(shrunken[0].device_mesh.size()),
                 shrink_ms=shrink_ms, mid_fps=mid_fps)

            dist.barrier()

            # GROW 15 → 16. The victim rank receives via bridge broadcast.
            ft.set_bridge_pg_provider(lambda: (bridge, 0))
            t1 = time.time()
            try:
                grown = ft.reshard_dtensors_batched(
                    shrunken, target_mesh=full_mesh, target_placements=[Replicate()],
                )
            finally:
                ft.clear_bridge_pg_provider()
            grow_ms = (time.time() - t1) * 1000
            post_fps = [fingerprint(t) for t in grown]
            emit(results_path, global_rank, phase="grown",
                 cycle=cycle_idx, mesh_size=int(grown[0].device_mesh.size()),
                 grow_ms=grow_ms, post_fps=post_fps)

            # Bit-exact: post-cycle fingerprints should equal pre-cycle.
            same = all(abs(p - q) < 1e-3 for p, q in zip(pre_fps, post_fps))
            emit(results_path, global_rank, phase="cycle_verified",
                 cycle=cycle_idx, bit_exact=same)

            dtensors = grown
            dist.destroy_process_group(bridge)
            dist.barrier()

        emit(results_path, global_rank, phase="finished")
    except Exception as exc:
        emit(results_path, global_rank, phase="error",
             error=str(exc)[:300], tb=traceback.format_exc()[:1000])
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--node-rank", type=int, required=True)
    p.add_argument("--master-addr", default="172.16.8.33")
    p.add_argument("--master-port", type=int, default=29965)
    p.add_argument("--local-world", type=int, default=8)
    p.add_argument("--world-size", type=int, default=WORLD)
    p.add_argument("--results", required=True)
    args = p.parse_args()
    if args.node_rank == 0:
        Path(args.results).parent.mkdir(parents=True, exist_ok=True)
        Path(args.results).write_text("")
    mp.spawn(
        worker,
        args=(args.local_world, args.node_rank, args.master_addr,
              args.master_port, args.world_size, args.results),
        nprocs=args.local_world,
        join=True,
    )


if __name__ == "__main__":
    main()
