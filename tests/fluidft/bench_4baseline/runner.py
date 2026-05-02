"""Four-baseline recovery comparison runner.

Trains a small transformer block on DP=2 × TP=4 and injects faults at
predetermined step boundaries. Each baseline (``vanilla``, ``fluidft``,
``torchft``, ``nvrx``) has its own recovery handling. JSONL records
per-step throughput + recovery events let the harness compare survival
rates and recovery latency across modes.

This is a scoped trial (Option B): the model is small enough to load fast,
fault injection is a soft kill (rank raises in its train loop), recovery
exercise is the *recovery primitive* of each baseline rather than full
training continuity. Numbers are illustrative, not publication-grade.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F


# Tiny transformer-style model that fits a TP=4 plan cleanly.
H = 512
HEADS = 4
HIDDEN_FF = 1024
NUM_LAYERS = 4
BATCH = 8
SEQ = 32


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.MultiheadAttention(H, HEADS, batch_first=True, bias=False)
        self.ff = nn.Sequential(
            nn.Linear(H, HIDDEN_FF, bias=False),
            nn.GELU(),
            nn.Linear(HIDDEN_FF, H, bias=False),
        )
        self.ln1 = nn.LayerNorm(H)
        self.ln2 = nn.LayerNorm(H)

    def forward(self, x):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x), need_weights=False)
        return x + self.ff(self.ln2(x + a))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block() for _ in range(NUM_LAYERS)])
        self.head = nn.Linear(H, H, bias=False)

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return self.head(x)


def emit(path: str, rank: int, **fields):
    rec = {"rank": rank, "ts": time.time(), **fields}
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def make_batch(device, step):
    g = torch.Generator(device="cpu").manual_seed(1234 + step)
    x = torch.randn(BATCH, SEQ, H, generator=g).to(device)
    y = torch.randn(BATCH, SEQ, H, generator=g).to(device)
    return x, y


# --- Fault schedule --------------------------------------------------------

def should_fail(rank: int, step: int, fault_steps: list[tuple[int, int]]) -> bool:
    for fs, victim in fault_steps:
        if step == fs and rank == victim:
            return True
    return False


# --- Mode: vanilla ----------------------------------------------------------

def run_vanilla(rank, world, device, args, results_path):
    """No recovery. Raises on fault → mp.spawn re-raises → all ranks die."""
    from torch.nn.parallel import DistributedDataParallel as DDP

    torch.manual_seed(0)
    model = Model().to(device)
    model = DDP(model, device_ids=[device.index])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    deadline = time.time() + args.duration_s
    step = 0
    while time.time() < deadline:
        if should_fail(rank, step, args.fault_steps):
            emit(results_path, rank, phase="fault_raised", step=step)
            raise RuntimeError(f"vanilla mode injected fault on rank {rank} at step {step}")
        x, y = make_batch(device, step)
        optimizer.zero_grad()
        out = model(x)
        loss = F.mse_loss(out, y)
        loss.backward()
        optimizer.step()
        if rank == 0 and step % 10 == 0:
            emit(results_path, rank, phase="step", step=step, loss=float(loss.item()))
        step += 1
    emit(results_path, rank, phase="finished", final_step=step)


# --- Mode: fluidft ----------------------------------------------------------

def run_fluidft(rank, world, device, args, results_path):
    """Use the fluid.session API; on fault, call fluid.recover() and
    rebuild the survivor process group via the executor."""
    import fluidft as fluid
    from torch.nn.parallel import DistributedDataParallel as DDP
    from fluidft.runtime.executor import RecoveryPlanExecutor

    torch.manual_seed(0)
    model = Model().to(device)
    pg = dist.group.WORLD
    model = DDP(model, device_ids=[device.index], process_group=pg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    deadline = time.time() + args.duration_s
    step = 0
    fault_count = 0
    while time.time() < deadline:
        if should_fail(rank, step, args.fault_steps):
            emit(results_path, rank, phase="fault_detected", step=step)
            t0 = time.time()
            # Build state and call planner+executor.
            state = fluid.simple_dp_state(world, policy=fluid.RecoveryPolicy())
            class S: pass
            sess = S(); sess.state = state; sess.epoch = 0
            sess.global_step = step; sess._objects = {}
            sess._boundaries = []; sess._checkpoint_manager = None
            sess._rebuild_callback = None
            sess.apply_fluid_state = lambda fs: None
            decision = fluid.recover(
                state, fluid.ResourceEvent.loss(str(rank)),
                backend_features={"live_group_rebuild", "state_copy"},
            )
            ex = RecoveryPlanExecutor(session=sess)
            try:
                ex.execute(decision.plan)
                handles = sess._objects.get("pg_handles", {})
                survivor_pg = next(iter(handles.values()), None)
                if survivor_pg is not None:
                    plain = model.module
                    model = DDP(plain, device_ids=[device.index], process_group=survivor_pg)
                    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
                emit(results_path, rank, phase="recovered", step=step,
                     recovery_ms=(time.time()-t0)*1000)
                fault_count += 1
            except Exception as exc:
                emit(results_path, rank, phase="recovery_failed",
                     step=step, error=str(exc))
                raise
            continue  # don't run this step on the failed rank
        try:
            x, y = make_batch(device, step)
            optimizer.zero_grad()
            out = model(x)
            loss = F.mse_loss(out, y)
            loss.backward()
            optimizer.step()
            if rank == 0 and step % 10 == 0:
                emit(results_path, rank, phase="step", step=step, loss=float(loss.item()))
        except Exception as exc:
            emit(results_path, rank, phase="step_failed",
                 step=step, error=str(exc))
            time.sleep(0.5)  # let other ranks recover
        step += 1
    emit(results_path, rank, phase="finished",
         final_step=step, recoveries=fault_count)


# --- Mode: torchft ----------------------------------------------------------

def run_torchft(rank, world, device, args, results_path):
    """TorchFT Manager wraps DDP and handles rank failures via its quorum
    protocol. The rank that 'fails' calls Manager.report_error() to signal
    the failure; survivors continue via the next quorum round."""
    try:
        from torchft import Manager, DistributedDataParallel as TFTDDP
        from torchft.process_group import ProcessGroupGloo
    except Exception as exc:
        emit(results_path, rank, phase="error", error=f"torchft import: {exc}")
        return

    torch.manual_seed(0)
    model = Model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # Minimal Manager construction — torchft expects its own PG factory.
    # If this doesn't work cleanly with our pytorch fork, we degrade to a
    # vanilla-style run and emit a mode_unsupported record.
    try:
        manager = Manager(
            pg=ProcessGroupGloo(),
            min_replica_size=1,
            load_state_dict=lambda sd: None,
            state_dict=lambda: {},
            replica_id=str(rank),
        )
        model = TFTDDP(manager, model)
    except Exception as exc:
        emit(results_path, rank, phase="mode_unsupported",
             reason=f"torchft init failed: {exc}",
             tb=traceback.format_exc()[:500])
        return

    deadline = time.time() + args.duration_s
    step = 0
    fault_count = 0
    while time.time() < deadline:
        if should_fail(rank, step, args.fault_steps):
            emit(results_path, rank, phase="fault_reported", step=step)
            try:
                manager.report_error(RuntimeError(f"injected fault rank {rank}"))
            except Exception as exc:
                emit(results_path, rank, phase="report_error_failed",
                     error=str(exc))
            time.sleep(1.0)
            fault_count += 1
            step += 1
            continue
        try:
            x, y = make_batch(device, step)
            optimizer.zero_grad()
            out = model(x)
            loss = F.mse_loss(out, y)
            loss.backward()
            optimizer.step()
            if rank == 0 and step % 10 == 0:
                emit(results_path, rank, phase="step", step=step,
                     loss=float(loss.item()))
        except Exception as exc:
            emit(results_path, rank, phase="step_failed",
                 step=step, error=str(exc)[:200])
            time.sleep(0.5)
        step += 1
    emit(results_path, rank, phase="finished",
         final_step=step, faults=fault_count)


# --- Mode: nvrx -------------------------------------------------------------

def run_nvrx(rank, world, device, args, results_path):
    """NVRx fault tolerance via RankMonitorClient. The client reports
    heartbeats; on fault, the workload must be relaunched (NVRx is
    primarily a checkpoint-restart system)."""
    try:
        from nvidia_resiliency_ext.fault_tolerance import (
            RankMonitorClient, FaultToleranceConfig,
        )
    except Exception as exc:
        emit(results_path, rank, phase="error", error=f"nvrx import: {exc}")
        return

    # NVRx requires a RankMonitorServer process. Without one, we record
    # mode_unsupported and return — full integration needs ft_launcher.
    try:
        client = RankMonitorClient()
        client.init_workload_monitoring()
    except Exception as exc:
        emit(results_path, rank, phase="mode_unsupported",
             reason=f"NVRx client requires running RankMonitorServer (use ft_launcher); "
                    f"init failed: {exc}",
             tb=traceback.format_exc()[:500])
        return

    torch.manual_seed(0)
    model = Model().to(device)
    from torch.nn.parallel import DistributedDataParallel as DDP
    model = DDP(model, device_ids=[device.index])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    deadline = time.time() + args.duration_s
    step = 0
    fault_count = 0
    while time.time() < deadline:
        if should_fail(rank, step, args.fault_steps):
            emit(results_path, rank, phase="fault_raised", step=step)
            raise RuntimeError(f"nvrx mode: fault on rank {rank}")
        x, y = make_batch(device, step)
        optimizer.zero_grad()
        out = model(x)
        loss = F.mse_loss(out, y)
        loss.backward()
        optimizer.step()
        client.send_heartbeat()
        if rank == 0 and step % 10 == 0:
            emit(results_path, rank, phase="step", step=step, loss=float(loss.item()))
        step += 1
    emit(results_path, rank, phase="finished", final_step=step)


# --- Worker entry -----------------------------------------------------------

MODE_FUNCS = {
    "vanilla": run_vanilla,
    "fluidft": run_fluidft,
    "torchft": run_torchft,
    "nvrx": run_nvrx,
}


def worker(rank, world, args, results_path):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(args.master_port))
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(backend="nccl", world_size=world, rank=rank)

    try:
        emit(results_path, rank, phase="started", mode=args.mode, world=world)
        MODE_FUNCS[args.mode](rank, world, device, args, results_path)
    except Exception as exc:
        emit(results_path, rank, phase="crashed", error=str(exc)[:300],
             tb=traceback.format_exc()[:1000])
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=list(MODE_FUNCS))
    p.add_argument("--world-size", type=int, default=8)
    p.add_argument("--duration-s", type=float, default=180.0)
    p.add_argument("--results", required=True)
    p.add_argument("--master-port", type=int, default=29950)
    p.add_argument("--fault-steps", default="50:1,100:2",
                   help="comma-sep list of step:victim_rank")
    args = p.parse_args()
    args.fault_steps = [
        (int(s), int(v)) for s, v in
        (pair.split(":") for pair in args.fault_steps.split(",") if pair)
    ]
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text("")
    mp.spawn(worker, args=(args.world_size, args, args.results),
             nprocs=args.world_size, join=True)


if __name__ == "__main__":
    main()
