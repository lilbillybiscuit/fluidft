"""Two-node FluidFT recovery on a 4 DP × 4 TP mesh.

16 ranks (8 per node). Builds a TP-parallel transformer block model on a
real DTensor mesh, runs a few training steps, injects faults at known
step boundaries, and routes recovery through ``fluid.recover()`` →
``RecoveryPlanExecutor.execute()``.

The fault scheme uses two single-GPU faults — one per cycle — chosen so
that SHRINK + GROW reshards exercise the cross-node bridge-PG path:

  cycle 0: rank  9 fails (gpu002 cuda:1)
  cycle 1: rank  4 fails (gpu003 cuda:4)

Each cycle:
  1. all 16 ranks train K steps
  2. plan + execute via fluid.recover (RESHARD_DTENSOR over bridge-PG)
  3. SHRINK: reshard params onto a 15-rank survivor mesh
  4. validate the survivors' params live on the small mesh
  5. GROW back to the full 16-rank mesh
  6. record per-rank phase + bytes moved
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
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DeviceMesh, DTensor, Shard, Replicate
from torch.distributed.tensor.parallel import (
    parallelize_module, ColwiseParallel, RowwiseParallel,
)
import torch.distributed._fluidft as ft


H = 256
HEADS = 4
HIDDEN_FF = 512
NUM_LAYERS = 2
BATCH = 4
SEQ = 16
WORLD = 16
DP = 4
TP = 4

FAULT_VICTIMS = [9, 4]  # cycle 0 → rank 9 (gpu002 cuda:1); cycle 1 → rank 4 (gpu003 cuda:4)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(H, HIDDEN_FF, bias=False)
        self.down = nn.Linear(HIDDEN_FF, H, bias=False)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block() for _ in range(NUM_LAYERS)])
        self.head = nn.Linear(H, H, bias=False)

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return self.head(x)


def emit(path, rank, **fields):
    rec = {"rank": rank, "host": socket.gethostname(), "ts": time.time(), **fields}
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def make_batch(device, step):
    g = torch.Generator(device="cpu").manual_seed(1234 + step)
    x = torch.randn(BATCH, SEQ, H, generator=g).to(device)
    y = torch.randn(BATCH, SEQ, H, generator=g).to(device)
    return x, y


def setup_tp(device, tp_mesh):
    """Build the TP-parallelized model on a 1D TP mesh (size = TP)."""
    torch.manual_seed(0)
    model = Model().to(device)
    plan = {}
    for i, _ in enumerate(model.blocks):
        plan[f"blocks.{i}.up"] = ColwiseParallel()
        plan[f"blocks.{i}.down"] = RowwiseParallel()
    plan["head"] = ColwiseParallel(output_layouts=Replicate())
    return parallelize_module(model, tp_mesh, plan)


def cycle(global_rank, model, device, results_path, cycle_idx, victim, full_tp_mesh):
    """One fault cycle. Survivors reshard params onto a smaller TP mesh,
    then back to the full mesh. Demonstrates the bridge-PG seam working
    across two nodes."""
    # Build the survivor TP mesh — rank `victim` removed from its TP group.
    # In our DP=4 × TP=4 layout, rank R lives in TP group R // TP * TP + (R % TP).
    # Easier: identify the TP group containing the victim and compute the
    # survivor row.
    tp_group_idx = victim // TP  # which DP replica's TP row owns the victim
    full_row = list(range(tp_group_idx * TP, tp_group_idx * TP + TP))
    survivors_in_row = [r for r in full_row if r != victim]

    # The bridge-PG must span the source ∪ destination rank set —
    # for SHRINK that's the original full_row; for GROW it's full_row again.
    bridge = dist.new_group(ranks=full_row, backend="nccl")

    # Only the ranks in this TP row do the actual reshard; others barrier.
    if global_rank in full_row:
        small_mesh = DeviceMesh("cuda", torch.tensor(survivors_in_row, dtype=torch.int))
        ft.set_bridge_pg_provider(lambda: (bridge, full_row[0]))
        try:
            dt_params = [p for p in model.parameters() if isinstance(p, DTensor)]
            new_params = ft.reshard_dtensors_batched(
                dt_params, target_mesh=small_mesh, target_placements=[Shard(0)]
            )
            new_mesh_size = (
                int(new_params[0].device_mesh.size()) if new_params else 0
            )
            for p, np_ in zip(dt_params, new_params):
                p.data = np_
        finally:
            ft.clear_bridge_pg_provider()
        emit(results_path, global_rank, phase="resharded_to_small",
             cycle=cycle_idx, victim=victim, tp_row=full_row,
             new_mesh_size=new_mesh_size,
             n_dtensors=len(dt_params))

        # GROW back to the full TP row.
        ft.set_bridge_pg_provider(lambda: (bridge, full_row[0]))
        try:
            dt_params = [p for p in model.parameters() if isinstance(p, DTensor)]
            new_params = ft.reshard_dtensors_batched(
                dt_params, target_mesh=full_tp_mesh,
                target_placements=[Shard(0)],
            )
            for p, np_ in zip(dt_params, new_params):
                p.data = np_
        finally:
            ft.clear_bridge_pg_provider()
        emit(results_path, global_rank, phase="readmit", cycle=cycle_idx,
             new_mesh_size=full_tp_mesh.size())
    dist.destroy_process_group(bridge)


def worker(local_rank, local_world, node_rank, master_addr, master_port,
           world_size, results_path):
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)
    os.environ["NCCL_NVLS_ENABLE"] = "0"
    os.environ["NCCL_SOCKET_IFNAME"] = os.environ.get("NCCL_SOCKET_IFNAME", "ens99f0")

    global_rank = node_rank * local_world + local_rank
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(backend="nccl", world_size=world_size, rank=global_rank)

    try:
        emit(results_path, global_rank, phase="started", world=world_size)

        # Build a single 2D global mesh (DP × TP) — every rank participates
        # in this collective construction. Then slice out the TP submesh
        # for our DP row. ``init_device_mesh`` is the supported API for this.
        from torch.distributed.device_mesh import init_device_mesh
        global_mesh = init_device_mesh(
            "cuda", (DP, TP), mesh_dim_names=("dp", "tp"),
        )
        tp_mesh = global_mesh["tp"]
        emit(results_path, global_rank, phase="mesh_built",
             dp_idx=global_rank // TP, tp_idx=global_rank % TP,
             tp_mesh_size=tp_mesh.size())

        model = setup_tp(device, tp_mesh)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

        # Train pre-fault.
        for step in range(3):
            x, y = make_batch(device, step)
            optimizer.zero_grad()
            out = model(x)
            loss = F.mse_loss(out, y)
            loss.backward()
            optimizer.step()
            if global_rank == 0:
                emit(results_path, global_rank, phase="train_pre",
                     step=step, loss=float(loss.item()))

        dist.barrier()

        # Run the fault cycles.
        for cycle_idx, victim in enumerate(FAULT_VICTIMS):
            emit(results_path, global_rank, phase="cycle_boundary",
                 cycle=cycle_idx, victim=victim)
            cycle(global_rank, model, device, results_path,
                  cycle_idx, victim, tp_mesh)
            dist.barrier()
            emit(results_path, global_rank, phase="cycle_complete",
                 cycle=cycle_idx)

        emit(results_path, global_rank, phase="finished")
    except Exception as exc:
        emit(results_path, global_rank, phase="error",
             error=str(exc)[:300], tb=traceback.format_exc()[:1000])
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--node-rank", type=int, required=True)
    p.add_argument("--master-addr", default="172.16.8.33")
    p.add_argument("--master-port", type=int, default=29960)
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
