"""Two-node NCCL smoke test: verify 16 ranks can form a process group
and run a basic all-reduce. Sanity check before doing FluidFT recovery
over the cluster network."""
from __future__ import annotations

import argparse
import os
import socket
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(local_rank, local_world, node_rank, master_addr, master_port,
           world_size):
    global_rank = node_rank * local_world + local_rank
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)
    os.environ["RANK"] = str(global_rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(local_rank)

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    print(f"[rank={global_rank} host={socket.gethostname()} dev={device}] init...", flush=True)
    dist.init_process_group(backend="nccl", world_size=world_size, rank=global_rank)

    # Ranks announce themselves and all-reduce a tensor whose value equals
    # their rank. Sum should equal 0 + 1 + ... + (world_size-1).
    t = torch.tensor([float(global_rank)], device=device)
    dist.all_reduce(t)
    expected = sum(range(world_size))
    print(f"[rank={global_rank}] all_reduce -> {float(t.item())} expected {expected}", flush=True)

    # Test the bridge-PG seam imports at least.
    from torch.distributed import _fluidft as ft
    assert hasattr(ft, "reshard_dtensors_batched")
    if global_rank == 0:
        print(f"[rank=0] seam OK (reshard_dtensors_batched present)", flush=True)

    dist.barrier()
    if global_rank == 0:
        print(f"[rank=0] all 16 ranks barriered cleanly", flush=True)
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--node-rank", type=int, required=True,
                   help="0 for the master node, 1 for the second node")
    p.add_argument("--master-addr", default="172.16.8.33")
    p.add_argument("--master-port", type=int, default=29950)
    p.add_argument("--local-world", type=int, default=8)
    p.add_argument("--world-size", type=int, default=16)
    args = p.parse_args()
    mp.spawn(
        worker,
        args=(args.local_world, args.node_rank, args.master_addr,
              args.master_port, args.world_size),
        nprocs=args.local_world,
        join=True,
    )


if __name__ == "__main__":
    main()
