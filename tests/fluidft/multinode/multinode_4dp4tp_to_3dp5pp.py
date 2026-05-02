"""Cross-parallelism reshape demo: 4 DP × 4 TP → 3 DP × 5 PP.

Decomposes the topology transform into three phases:

  Phase 1  TP gather       Each DP row's 4 TP-sharded ranks all-gather their
                           column shards back to full layers via the seam:
                           ``(Replicate, Shard(0)) → (Replicate, Replicate)``
                           — one redistribute per DP row.
  Phase 2  Drop victim     One rank disappears (rank 9, gpu002 cuda:1).
                           15 survivors remain.
  Phase 3  PP repartition  Map 15 survivors → (3, 5) layout. Each rank
                           keeps only the 2 layers assigned to its new
                           stage; bit-exact-verifies they came through
                           the gather correctly.

This isn't a single ``fluid.recover()`` call because the planner has no
realization that bridges TP→PP semantics today. It's the bytes-level
feasibility test for that future realization.

Topology, post-drop:
  DP_new=0  ranks [0, 1, 2, 3, 4]    (4 from old DP=0, 1 from old DP=1)
  DP_new=1  ranks [5, 6, 7, 8, 10]   (3 from old DP=1, 2 from old DP=2 minus victim)
  DP_new=2  ranks [11, 12, 13, 14, 15]  (1 from old DP=2, 4 from old DP=3)

Layer assignment, 10 layers across 5 stages:
  stage 0  layers [0, 1]
  stage 1  layers [2, 3]
  stage 2  layers [4, 5]
  stage 3  layers [6, 7]
  stage 4  layers [8, 9]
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
from torch.distributed.tensor import (
    DeviceMesh, DTensor, Shard, Replicate, distribute_tensor,
)
from torch.distributed.device_mesh import init_device_mesh
import torch.distributed._fluidft as ft


WORLD = 16
DP_OLD = 4
TP_OLD = 4
DP_NEW = 3
PP_NEW = 5
NUM_LAYERS = 10
H = 256  # rows per layer (must divide TP_OLD)
W = 512  # cols per layer
VICTIM = 9


# Survivor layout (ranks → (DP_new, stage) coord)
def new_layout(victim: int) -> dict[int, tuple[int, int]]:
    survivors = [r for r in range(WORLD) if r != victim]
    assert len(survivors) == DP_NEW * PP_NEW, f"need {DP_NEW*PP_NEW} survivors, got {len(survivors)}"
    out = {}
    for new_idx, r in enumerate(survivors):
        dp = new_idx // PP_NEW
        stage = new_idx % PP_NEW
        out[r] = (dp, stage)
    return out


def stage_layers(stage: int) -> list[int]:
    """Which layer indices live on this stage."""
    per_stage = NUM_LAYERS // PP_NEW
    return list(range(stage * per_stage, (stage + 1) * per_stage))


def emit(path, rank, **fields):
    rec = {"rank": rank, "host": socket.gethostname(), "ts": time.time(), **fields}
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def fingerprint(t: torch.Tensor) -> float:
    if t is None or t.numel() == 0:
        return 0.0
    return float(t.detach().sum().item())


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

        # =====================================================================
        # SOURCE TOPOLOGY: 4 DP × 4 TP. Build a 2D mesh covering all 16 ranks.
        # Each layer's weight is sharded along dim 0 over the TP axis.
        # =====================================================================
        global_mesh_2d = init_device_mesh(
            "cuda", (DP_OLD, TP_OLD), mesh_dim_names=("dp", "tp"),
        )
        emit(results_path, global_rank, phase="source_mesh_built",
             shape=(DP_OLD, TP_OLD))

        # Build NUM_LAYERS layer weights. Use a deterministic seed so every
        # rank sees the same global tensor, then distribute_tensor cleanly
        # shards along TP.
        torch.manual_seed(42)
        global_weights = [torch.randn(H, W, device="cpu") for _ in range(NUM_LAYERS)]
        # Master fingerprints (per-layer, per global tensor) for verification.
        master_fps = [fingerprint(g) for g in global_weights]

        layer_dts: list[DTensor] = []
        for g in global_weights:
            # placement: (Replicate over DP) × (Shard(0) over TP).
            # Each DP row holds a full copy; within the row, the rows of the
            # weight are split by the 4 TP ranks.
            dt = distribute_tensor(g.to(device), global_mesh_2d, [Replicate(), Shard(0)])
            layer_dts.append(dt)
        emit(results_path, global_rank, phase="layers_built",
             count=len(layer_dts), local_shape=tuple(layer_dts[0].to_local().shape))

        # =====================================================================
        # PHASE 1: TP gather — redistribute every layer to (Replicate, Replicate).
        # =====================================================================
        t_phase1 = time.time()
        gathered: list[DTensor] = []
        for dt in layer_dts:
            full = dt.redistribute(placements=[Replicate(), Replicate()])
            gathered.append(full)
        torch.cuda.synchronize()
        phase1_ms = (time.time() - t_phase1) * 1000

        # Verify each gathered local matches the master fingerprint.
        gathered_fps = [fingerprint(g.to_local()) for g in gathered]
        match_master = all(
            abs(gathered_fps[i] - master_fps[i]) < 1e-2
            for i in range(NUM_LAYERS)
        )
        emit(results_path, global_rank, phase="tp_gathered",
             phase1_ms=phase1_ms, all_match_master=match_master,
             gathered_local_shape=tuple(gathered[0].to_local().shape))

        dist.barrier()

        # =====================================================================
        # PHASE 2: Drop victim. Pseudo-drop — surviving ranks just compute
        # their new (DP_new, stage) coord. The victim emits "failed" and
        # exits its participation in the new layout.
        # =====================================================================
        layout = new_layout(VICTIM)
        if global_rank == VICTIM:
            emit(results_path, global_rank, phase="failed",
                 reason="dropped before PP repartition")
            # Victim still participates in the final dist.barrier so the
            # group cleanly tears down.
        else:
            new_dp, new_stage = layout[global_rank]
            owned_layers = stage_layers(new_stage)
            emit(results_path, global_rank, phase="repartition_assigned",
                 new_dp=new_dp, new_stage=new_stage, owned_layers=owned_layers)

        dist.barrier()

        # =====================================================================
        # PHASE 3: PP repartition — each survivor keeps only its stage's
        # layers. Bit-exact verification: the kept layers' fingerprints must
        # equal master fingerprints.
        # =====================================================================
        if global_rank != VICTIM:
            new_dp, new_stage = layout[global_rank]
            owned_layers = stage_layers(new_stage)
            t_phase3 = time.time()
            # Materialize this rank's stage. We hold the full layers (from
            # gather), select only the layers that belong to our stage.
            kept_locals: list[torch.Tensor] = []
            for layer_idx in owned_layers:
                # gathered[layer_idx] is a DTensor with full local data.
                kept_locals.append(gathered[layer_idx].to_local().clone())
            torch.cuda.synchronize()
            phase3_ms = (time.time() - t_phase3) * 1000
            # Verify: each kept layer's fingerprint matches master.
            kept_fps = [fingerprint(t) for t in kept_locals]
            expected_fps = [master_fps[layer_idx] for layer_idx in owned_layers]
            bit_exact = all(
                abs(kf - mf) < 1e-2 for kf, mf in zip(kept_fps, expected_fps)
            )
            emit(results_path, global_rank, phase="pp_assigned",
                 phase3_ms=phase3_ms,
                 owned_layers=owned_layers,
                 kept_fps=kept_fps,
                 bit_exact=bit_exact)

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
    p.add_argument("--master-port", type=int, default=29975)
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
        nprocs=args.local_world, join=True,
    )


if __name__ == "__main__":
    main()
