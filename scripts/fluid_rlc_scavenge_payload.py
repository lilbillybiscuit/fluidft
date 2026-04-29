#!/usr/bin/env python3
"""Small Fluid-RLC validation payload for scavenge_gpu Slurm jobs."""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path
from urllib import request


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
    with request.urlopen(req, timeout=10) as response:
        return json.loads(response.read().decode())


def _event(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps({"timestamp": time.time(), **row}, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "ddp"], required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--checkpoint-every", type=int, default=4)
    args = parser.parse_args(argv)

    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.nn.parallel import DistributedDataParallel

    run_dir = Path(args.run_dir)
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    job_id = os.environ.get("FLUID_JOB_ID", f"fluid-rlc-{os.environ.get('SLURM_JOB_ID', 'local')}")
    control_url = os.environ.get("FLUID_COORDINATOR_URL")
    events_path = run_dir / "events" / f"rank_{rank}.jsonl"

    cuda_available = torch.cuda.is_available()
    device = torch.device("cpu")
    backend = "gloo"
    if cuda_available:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"
    if world_size > 1 and dist.is_available() and not dist.is_initialized():
        dist.init_process_group(backend)

    ready = {
        "job_id": job_id,
        "kind": "trainer_ready",
        "rank": rank,
        "world_size": world_size,
        "mode": args.mode,
        "backend": backend,
        "host": socket.gethostname(),
        "cuda_available": cuda_available,
        "cuda_device_name": torch.cuda.get_device_name(local_rank) if cuda_available else None,
    }
    _post(control_url, "/v1/jobs/register", {"job_id": job_id, "mode": args.mode})
    _post(control_url, "/v1/events", ready)
    _post(control_url, f"/v1/ranks/{rank}/heartbeat", ready)
    _event(events_path, ready)

    torch.manual_seed(1234 + rank)
    model = nn.Sequential(nn.Linear(args.hidden, args.hidden), nn.ReLU(), nn.Linear(args.hidden, 1)).to(device)
    if world_size > 1:
        ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if cuda_available else {}
        model = DistributedDataParallel(model, **ddp_kwargs)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()

    started = time.time()
    status = "completed"
    try:
        for step in range(args.steps):
            x = torch.randn(args.batch_size, args.hidden, device=device)
            y = torch.randn(args.batch_size, 1, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            if cuda_available:
                torch.cuda.synchronize(device)
            row = {
                "job_id": job_id,
                "kind": "metric_step",
                "rank": rank,
                "step": step,
                "world_size": world_size,
                "loss": float(loss.detach().cpu()),
                "mode": args.mode,
            }
            _post(control_url, "/v1/events", row)
            _post(control_url, f"/v1/ranks/{rank}/heartbeat", {**row, "step": step})
            _event(events_path, row)
            if rank == 0 and args.checkpoint_every > 0 and step and step % args.checkpoint_every == 0:
                ckpt_dir = run_dir / "checkpoints"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                ckpt_id = f"step-{step}"
                ckpt_path = ckpt_dir / f"{ckpt_id}.pt"
                torch.save({"step": step, "model": model.state_dict()}, ckpt_path)
                ckpt = {"checkpoint_id": ckpt_id, "path": str(ckpt_path), "step": step}
                _post(control_url, f"/v1/jobs/{job_id}/checkpoints", ckpt)
                _post(control_url, f"/v1/jobs/{job_id}/checkpoints/{ckpt_id}/commit", {})
                _event(events_path, {"job_id": job_id, "kind": "checkpoint_committed", **ckpt})
    except Exception as exc:
        status = "failed"
        failure = {"job_id": job_id, "kind": "trainer_failed", "rank": rank, "mode": args.mode, "error": repr(exc)}
        try:
            _post(control_url, "/v1/events", failure)
        finally:
            _event(events_path, failure)
        raise
    finally:
        complete = {
            "job_id": job_id,
            "kind": "trainer_complete" if status == "completed" else "trainer_exited",
            "rank": rank,
            "mode": args.mode,
            "elapsed_s": time.time() - started,
            "status": status,
        }
        try:
            _post(control_url, "/v1/events", complete)
        except Exception:
            pass
        _event(events_path, complete)
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
