"""No-fault overhead bench.

Compares per-step wall time of:
  (a) plain training (no FluidFT)
  (b) training inside `with sess.boundary(...)` (FluidFT instrumented)

Same model, same data, same seed, same 2-D (DP x TP) mesh. Default 8 GPUs,
Qwen 7B + GSM8K, DP=2 x TP=4 (override via DP_SIZE/TP_SIZE env). 24 steps
each, first 4 dropped as warmup. Reports median, mean, p99, and per-step delta.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "3way"))
from common import (  # noqa: E402
    SEED,
    build_2d_mesh,
    build_model_and_loader,
    cuda_set_device,
    dp_allreduce_grads,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--mode", choices=["plain", "fluidft"], required=True)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))

    device = cuda_set_device(local_rank)
    torch.manual_seed(SEED)
    backend = "nccl" if device.startswith("cuda") else "gloo"
    dist.init_process_group(backend=backend,
                             timeout=datetime.timedelta(seconds=30))

    mesh_info = build_2d_mesh(device=device, world=world, rank=rank)
    model, optimizer, loader, _ = build_model_and_loader(
        device=device, rank=rank, world=world, mesh_info=mesh_info,
    )

    sess = None
    if args.mode == "fluidft":
        import fluidft as fluid
        policy = fluid.RecoveryPolicy(
            allow=[fluid.Allow.RebalanceWork, fluid.Allow.RestoreCheckpoint],
        )
        sess = fluid.session(policy=policy, backend="pytorch", job_name="overhead_bench")
        sess.__enter__()

    losses: list[float] = []
    walls: list[float] = []
    batches = iter(loader)
    for step in range(args.steps):
        try:
            batch = next(batches)
        except StopIteration:
            batches = iter(loader)
            batch = next(batches)
        batch = {k: v.to(device) for k, v in batch.items()}

        t0 = time.time()
        if sess is not None:
            with sess.boundary("train_step", step=step):
                optimizer.zero_grad(set_to_none=True)
                out = model(**batch)
                loss = out.loss
                loss.backward()
                dp_allreduce_grads(model, mesh_info.dp_group)
                optimizer.step()
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
        else:
            optimizer.zero_grad(set_to_none=True)
            out = model(**batch)
            loss = out.loss
            loss.backward()
            dp_allreduce_grads(model, mesh_info.dp_group)
            optimizer.step()
            if device.startswith("cuda"):
                torch.cuda.synchronize()
        walls.append(time.time() - t0)
        losses.append(float(loss.detach().cpu()))

    if sess is not None:
        try:
            sess.__exit__(None, None, None)
        except Exception:
            pass

    if rank == 0:
        steady = walls[args.warmup:]
        report = {
            "mode": args.mode,
            "rank": rank, "world": world, "steps": args.steps,
            "warmup": args.warmup,
            "wall_per_step_s": walls,
            "losses": losses,
            "median_steady_s": statistics.median(steady),
            "mean_steady_s": statistics.mean(steady),
            "p99_steady_s": sorted(steady)[max(0, int(len(steady) * 0.99) - 1)],
            "stdev_steady_s": statistics.stdev(steady) if len(steady) > 1 else 0,
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"[rank 0] mode={args.mode} median={report['median_steady_s']*1000:.2f}ms "
              f"mean={report['mean_steady_s']*1000:.2f}ms")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
