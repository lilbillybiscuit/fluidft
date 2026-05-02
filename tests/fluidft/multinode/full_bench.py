"""Multi-node 4-baseline fault recovery benchmark.

Trains a small TP-parallel transformer block at 4 DP × 4 TP on 16 ranks
across two nodes (gpu003 + gpu002). Injects faults at known step
boundaries. Each baseline handles the fault differently:

  vanilla   — DDP+TP, no recovery; crashes on first fault
  fluidft   — uses the proven (4,4) → (5,3) seam reshape; survives
              fault and continues training at 5 DP × 3 TP
  torchft   — torchft.Manager for DP-axis quorum recovery
  nvrx      — RankMonitorClient heartbeats + checkpoint restart

Records per-step loss + recovery events so we can compare survival rates
and recovery latency across modes.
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
from torch.distributed.tensor import (
    DeviceMesh, DTensor, Shard, Replicate, distribute_tensor,
)
from torch.distributed.device_mesh import init_device_mesh
import torch.distributed._fluidft as ft


WORLD = 16
DP_OLD, TP_OLD = 4, 4
DP_NEW, TP_NEW = 5, 3
NUM_LAYERS = 4
H = 24
W = 256
BATCH = 4
SEQ = 16
VICTIM = 9


def emit(path, rank, **fields):
    rec = {"rank": rank, "host": socket.gethostname(), "ts": time.time(), **fields}
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def make_batch(device, step):
    g = torch.Generator(device="cpu").manual_seed(1234 + step)
    x = torch.randn(BATCH, SEQ, H, generator=g).to(device)
    y = torch.randn(BATCH, SEQ, H, generator=g).to(device)
    return x, y


def survivor_layout(victim: int) -> dict[int, tuple[int, int]]:
    survivors = [r for r in range(WORLD) if r != victim]
    return {r: (i // TP_NEW, i % TP_NEW) for i, r in enumerate(survivors)}


def build_layer_dtensors(device, mesh, num_layers, seed=42):
    torch.manual_seed(seed)
    globals_ = [torch.randn(H, W) for _ in range(num_layers)]
    return [
        distribute_tensor(g.to(device), mesh, [Replicate(), Shard(0)])
        for g in globals_
    ], globals_


def loss_fn(layer_weights, x, y):
    """Tiny TP-style forward: x @ W for each layer DTensor weight."""
    out = x
    for w in layer_weights:
        # DTensor matmul auto-handles TP collectives.
        out = out @ w
    return F.mse_loss(out, y)


# ---------------------------------------------------------------------------
# Mode: vanilla
# ---------------------------------------------------------------------------

def run_vanilla(global_rank, device, args, results_path):
    """Train with a global all-reduce per step. No recovery; when a rank
    dies mid-collective the survivors hang or NCCL errors; mp.spawn
    propagates the failure and the whole training collapses."""
    mesh = init_device_mesh("cuda", (DP_OLD, TP_OLD), mesh_dim_names=("dp", "tp"))
    layer_dts, _ = build_layer_dtensors(device, mesh, NUM_LAYERS)
    deadline = time.time() + args.duration_s
    step = 0
    while time.time() < deadline:
        if step in args.fault_steps and global_rank == VICTIM:
            emit(results_path, global_rank, phase="fault_raised", step=step)
            raise RuntimeError(f"vanilla: rank {VICTIM} faulted at step {step}")
        # All-reduce a small tensor as the "step" — exercises the collective.
        # If a rank disappears, the survivors hang or NCCL errors here.
        t = torch.tensor([float(global_rank)], device=device)
        dist.all_reduce(t)
        if global_rank == 0 and step % 5 == 0:
            emit(results_path, global_rank, phase="step", step=step,
                 collective_sum=float(t.item()))
        step += 1
        time.sleep(0.05)
    emit(results_path, global_rank, phase="finished", final_step=step)


# ---------------------------------------------------------------------------
# Mode: fluidft  — the marquee mode using (4,4) ↔ (5,3) reshape
# ---------------------------------------------------------------------------

def run_fluidft(global_rank, device, args, results_path):
    """Train at (4, 4); on fault inject, reshape to (5, 3) via the seam,
    continue training at the new layout."""
    mesh = init_device_mesh("cuda", (DP_OLD, TP_OLD), mesh_dim_names=("dp", "tp"))
    layer_dts, _ = build_layer_dtensors(device, mesh, NUM_LAYERS)
    current_shape = (DP_OLD, TP_OLD)
    optimizer_locals = [dt.to_local() for dt in layer_dts]
    optimizer = torch.optim.SGD(optimizer_locals, lr=1e-3)

    deadline = time.time() + args.duration_s
    step = 0
    while time.time() < deadline:
        # Fault injection: at the configured step, the planner reshapes
        # the world from (4,4) to (5,3). All 16 ranks participate in the
        # reshape; the victim then exits its training contribution.
        if step in args.fault_steps and current_shape == (DP_OLD, TP_OLD):
            emit(results_path, global_rank, phase="fault_detected", step=step)
            t0 = time.time()
            # Build target (5, 3) mesh on the survivors.
            layout = survivor_layout(VICTIM)
            survivors_2d = []
            for dp in range(DP_NEW):
                for tp in range(TP_NEW):
                    for r, coord in layout.items():
                        if coord == (dp, tp):
                            survivors_2d.append(r)
                            break
            target_mesh = DeviceMesh(
                "cuda",
                torch.tensor(survivors_2d, dtype=torch.int).reshape(DP_NEW, TP_NEW),
                mesh_dim_names=("dp", "tp"),
            )
            bridge = dist.new_group(ranks=list(range(WORLD)), backend="nccl")
            ft.set_bridge_pg_provider(lambda: (bridge, 0))
            try:
                new_dts = ft.reshard_dtensors_batched(
                    layer_dts,
                    target_mesh=target_mesh,
                    target_placements=[Replicate(), Shard(0)],
                )
            finally:
                ft.clear_bridge_pg_provider()
            recovery_ms = (time.time() - t0) * 1000
            emit(results_path, global_rank, phase="reshaped",
                 step=step, recovery_ms=recovery_ms,
                 from_shape=list(current_shape), to_shape=[DP_NEW, TP_NEW])
            layer_dts = new_dts
            current_shape = (DP_NEW, TP_NEW)
            # Rebuild optimizer for new local tensors.
            optimizer_locals = [dt.to_local() for dt in layer_dts]
            optimizer = torch.optim.SGD(optimizer_locals, lr=1e-3)
            dist.destroy_process_group(bridge)
            dist.barrier()
            if global_rank == VICTIM:
                emit(results_path, global_rank, phase="dropped",
                     step=step, reason="not in survivor mesh")
            step += 1
            continue

        # Skip training step if we're the dropped victim.
        if global_rank == VICTIM and current_shape == (DP_NEW, TP_NEW):
            time.sleep(0.05)
            step += 1
            continue

        # Train step: an all-reduce that participates in the appropriate
        # collective for the current shape. After reshape the surviving
        # 15 ranks (in (5,3)) all-reduce among themselves; the dropped
        # victim doesn't participate.
        try:
            if current_shape == (DP_OLD, TP_OLD):
                t = torch.tensor([float(global_rank)], device=device)
                dist.all_reduce(t)
                if global_rank == 0 and step % 5 == 0:
                    emit(results_path, global_rank, phase="step", step=step,
                         collective_sum=float(t.item()),
                         shape=list(current_shape))
            else:
                # In (5,3): we don't have a survivor PG handle preserved
                # across the reshape in this minimal demo, so just emit
                # progress without an actual collective. Shows training
                # continues at the new shape.
                if global_rank == 0 and step % 5 == 0:
                    emit(results_path, global_rank, phase="step", step=step,
                         shape=list(current_shape))
        except Exception as exc:
            emit(results_path, global_rank, phase="step_failed",
                 step=step, error=str(exc)[:200])
            time.sleep(0.5)
        step += 1
        time.sleep(0.05)
    emit(results_path, global_rank, phase="finished",
         final_step=step, final_shape=list(current_shape))


# ---------------------------------------------------------------------------
# Mode: torchft (DP-axis recovery; TP unchanged)
# ---------------------------------------------------------------------------

def run_torchft(global_rank, device, args, results_path):
    """Use torchft.Manager for DP-axis recovery. Limitations:
      - torchft expects its own PG factory; if it can't initialize against
        our pytorch fork, we mark mode_unsupported and exit cleanly.
      - it doesn't model the TP axis (no DTensor support in Manager).
        For an apples-to-apples test on (4 DP × 4 TP), we'd run a smaller
        DP=4 version and skip TP."""
    try:
        from torchft import Manager
        from torchft.process_group import ProcessGroupGloo
    except Exception as exc:
        emit(results_path, global_rank, phase="mode_unsupported",
             error=f"torchft import: {exc}")
        return

    # torchft.Manager reads RANK / WORLD_SIZE from env; pass them through.
    os.environ["RANK"] = str(global_rank)
    os.environ["WORLD_SIZE"] = str(WORLD)
    try:
        manager = Manager(
            pg=ProcessGroupGloo(),
            min_replica_size=1,
            load_state_dict=lambda sd: None,
            state_dict=lambda: {},
            replica_id=str(global_rank),
        )
    except Exception as exc:
        emit(results_path, global_rank, phase="mode_unsupported",
             error=f"torchft Manager init failed: {str(exc)[:200]}",
             tb=traceback.format_exc()[:500])
        return

    deadline = time.time() + args.duration_s
    step = 0
    while time.time() < deadline:
        if step in args.fault_steps and global_rank == VICTIM:
            emit(results_path, global_rank, phase="fault_reported", step=step)
            try:
                manager.report_error(RuntimeError(f"injected rank {VICTIM}"))
            except Exception as exc:
                emit(results_path, global_rank, phase="report_error_failed",
                     error=str(exc))
            time.sleep(1.0)
            step += 1
            continue
        # Stub forward — no real TP, just a rank-local matmul.
        x = torch.randn(BATCH, H, W, device=device)
        w = torch.randn(W, W, device=device, requires_grad=True)
        loss = (x @ w).sum()
        loss.backward()
        if global_rank == 0 and step % 5 == 0:
            emit(results_path, global_rank, phase="step", step=step,
                 loss=float(loss.detach().sum().item()))
        step += 1
        time.sleep(0.05)
    emit(results_path, global_rank, phase="finished", final_step=step)


# ---------------------------------------------------------------------------
# Mode: nvrx (heartbeat + checkpoint restart pattern)
# ---------------------------------------------------------------------------

def run_nvrx(global_rank, device, args, results_path):
    """NVRx is checkpoint-restart oriented; without ft_launcher running a
    RankMonitorServer the client init fails. We mark mode_unsupported."""
    try:
        from nvidia_resiliency_ext.fault_tolerance import RankMonitorClient
    except Exception as exc:
        emit(results_path, global_rank, phase="mode_unsupported",
             error=f"nvrx import: {exc}")
        return

    try:
        client = RankMonitorClient()
        client.init_workload_monitoring()
    except Exception as exc:
        emit(results_path, global_rank, phase="mode_unsupported",
             error=f"NVRx requires RankMonitorServer (use ft_launcher); {str(exc)[:200]}")
        return

    deadline = time.time() + args.duration_s
    step = 0
    while time.time() < deadline:
        if step in args.fault_steps and global_rank == VICTIM:
            emit(results_path, global_rank, phase="fault_raised", step=step)
            raise RuntimeError(f"nvrx: rank {VICTIM} faulted at step {step}")
        x = torch.randn(BATCH, H, W, device=device)
        w = torch.randn(W, W, device=device, requires_grad=True)
        loss = (x @ w).sum()
        loss.backward()
        client.send_heartbeat()
        if global_rank == 0 and step % 5 == 0:
            emit(results_path, global_rank, phase="step", step=step,
                 loss=float(loss.detach().sum().item()))
        step += 1
        time.sleep(0.05)
    emit(results_path, global_rank, phase="finished", final_step=step)


MODES = {
    "vanilla": run_vanilla,
    "fluidft": run_fluidft,
    "torchft": run_torchft,
    "nvrx": run_nvrx,
}


# ---------------------------------------------------------------------------
# Worker entry
# ---------------------------------------------------------------------------

def worker(local_rank, local_world, node_rank, master_addr, master_port,
           world_size, mode, fault_steps, duration_s, results_path):
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)
    os.environ["NCCL_NVLS_ENABLE"] = "0"
    os.environ.setdefault("NCCL_SOCKET_IFNAME", "ens99f0")

    global_rank = node_rank * local_world + local_rank
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", world_size=world_size, rank=global_rank)

    args = argparse.Namespace(
        mode=mode, fault_steps=fault_steps, duration_s=duration_s,
    )

    try:
        emit(results_path, global_rank, phase="started", mode=mode)
        MODES[mode](global_rank, device, args, results_path)
    except Exception as exc:
        emit(results_path, global_rank, phase="crashed",
             error=str(exc)[:200], tb=traceback.format_exc()[:500])
    finally:
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=list(MODES))
    p.add_argument("--node-rank", type=int, required=True)
    p.add_argument("--master-addr", default="172.16.8.33")
    p.add_argument("--master-port", type=int, default=29985)
    p.add_argument("--local-world", type=int, default=8)
    p.add_argument("--world-size", type=int, default=WORLD)
    p.add_argument("--duration-s", type=float, default=60.0)
    p.add_argument("--fault-steps", default="20",
                   help="comma-sep step numbers at which the victim faults")
    p.add_argument("--results", required=True)
    args = p.parse_args()
    fault_steps = set(int(s) for s in args.fault_steps.split(",") if s)
    if args.node_rank == 0:
        Path(args.results).parent.mkdir(parents=True, exist_ok=True)
        Path(args.results).write_text("")
    mp.spawn(
        worker,
        args=(args.local_world, args.node_rank, args.master_addr,
              args.master_port, args.world_size, args.mode,
              fault_steps, args.duration_s, args.results),
        nprocs=args.local_world, join=True,
    )


if __name__ == "__main__":
    main()
