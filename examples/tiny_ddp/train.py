"""Tiny local PyTorch DDP acceptance demo for Fluid-RLC.

Runs on CPU with ``gloo`` under ``fluidrun`` and exercises the MVP path:
session preparation, Fluid sampler, weighted DDP hook, boundary snapshots,
checkpoint registry updates, coordinator heartbeats, and injectable events.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from urllib import request

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import TensorDataset

import fluidft as fluid


def _post(url: str | None, path: str, body: dict) -> dict | None:
    if not url:
        return None
    data = json.dumps(body).encode()
    req = request.Request(
        f"{url.rstrip('/')}{path}",
        data=data,
        headers={"content-type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=2) as response:
            return json.loads(response.read().decode())
    except Exception:
        return None


def _maybe_init_dist() -> None:
    if int(os.environ.get("WORLD_SIZE", "1")) <= 1:
        return
    if dist.is_available() and not dist.is_initialized():
        dist.init_process_group("gloo")


def _maybe_destroy_dist() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.environ.get("FLUID_POLICY_CONFIG"))
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--checkpoint-dir", default="./ckpts")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    _maybe_init_dist()
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    job_id = os.environ.get("FLUID_JOB_ID", "tiny-ddp")
    coord = os.environ.get("FLUID_COORDINATOR_URL")
    policy = fluid.RecoveryPolicy.from_yaml(args.config) if args.config else fluid.RecoveryPolicy()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    use_cuda = args.device == "cuda" or (
        args.device == "auto"
        and os.environ.get("FLUID_DISABLE_CUDA") != "1"
        and torch.cuda.is_available()
    )
    if use_cuda:
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")

    torch.manual_seed(1234 + rank)
    xs = torch.linspace(-1.0, 1.0, 128, device=device).unsqueeze(1)
    ys = 3.0 * xs + 0.5
    dataset = TensorDataset(xs, ys)
    model = nn.Linear(1, 1).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = nn.MSELoss()

    _post(coord, "/v1/jobs/register", {"job_id": job_id})
    _post(coord, f"/v1/ranks/{rank}/heartbeat", {"job_id": job_id, "world_size": world})

    try:
        with fluid.session(policy=policy, backend="pytorch", job_name=job_id) as sess:
            model, optimizer, _scheduler, loader = sess.prepare_ddp(
                model=model,
                optimizer=optimizer,
                dataset=dataset,
                batch_size=args.batch_size,
            )
            batches = iter(loader)
            for step in range(args.steps):
                slow = os.environ.get("FLUID_SLOW_RANK")
                if slow:
                    slow_rank, _, alpha = slow.partition(":")
                    if int(slow_rank) == rank:
                        time.sleep(max(0.0, 1.0 - float(alpha or "0.5")) * 0.05)
                        _post(coord, "/v1/events", {"job_id": job_id, "kind": "degrade", "rank": rank, "alpha": float(alpha or "0.5")})

                fail = os.environ.get("FLUID_FAIL_RANK_AT_STEP")
                if fail:
                    fail_step, _, fail_rank = fail.partition(":")
                    if int(fail_step) == step and int(fail_rank or rank) == rank:
                        _post(coord, "/v1/events", {"job_id": job_id, "kind": "loss", "rank": rank})
                        raise SystemExit(42)

                with sess.boundary("train_step", rank=rank, step=step):
                    try:
                        batch = next(batches)
                    except StopIteration:
                        batches = iter(loader)
                        batch = next(batches)
                    x, y = batch
                    pred = model(x)
                    loss = loss_fn(pred, y)
                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                if step and step % args.checkpoint_every == 0 and rank == 0:
                    record = sess.checkpoint_async(args.checkpoint_dir)
                    time.sleep(0.1)
                    _post(
                        coord,
                        f"/v1/jobs/{job_id}/checkpoints",
                        {"checkpoint_id": record.id, "path": record.path, "step": step},
                    )
                    _post(coord, f"/v1/jobs/{job_id}/checkpoints/{record.id}/commit", {})
                _post(coord, f"/v1/ranks/{rank}/heartbeat", {"job_id": job_id, "step": step})
        print(f"rank {rank} complete", flush=True)
    finally:
        _maybe_destroy_dist()


if __name__ == "__main__":
    main()
