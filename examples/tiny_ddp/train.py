"""Tiny Fluid-RLC DDP-style training example.

This example also runs as a single process. Under ``fluidrun`` each process
uses the rank/world-size environment variables and registers with the local
coordinator.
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

import fluidft as fluid


def _post(url: str, path: str, body: dict) -> None:
    data = json.dumps(body).encode()
    req = request.Request(
        f"{url.rstrip('/')}{path}",
        data=data,
        headers={"content-type": "application/json"},
        method="POST",
    )
    try:
        request.urlopen(req, timeout=2).read()
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.environ.get("FLUID_POLICY_CONFIG"))
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--checkpoint-dir", default="./ckpts")
    args = parser.parse_args()

    policy = fluid.RecoveryPolicy.from_yaml(args.config) if args.config else fluid.RecoveryPolicy()
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    job_id = os.environ.get("FLUID_JOB_ID", "tiny-ddp")
    coord = os.environ.get("FLUID_COORDINATOR_URL")
    if coord:
        _post(coord, "/v1/jobs/register", {"job_id": job_id})
        _post(coord, f"/v1/ranks/{rank}/heartbeat", {"job_id": job_id, "world_size": world})

    with fluid.session(policy=policy, backend="pytorch", job_name=job_id) as sess:
        sess._objects["world_size"] = world
        for step in range(args.steps):
            with sess.boundary("train_step", rank=rank):
                # Replace this with a normal PyTorch forward/backward step.
                time.sleep(0.01)
            if step and step % args.checkpoint_every == 0 and coord and rank == 0:
                checkpoint_id = f"step-{step}"
                _post(
                    coord,
                    f"/v1/jobs/{job_id}/checkpoints",
                    {
                        "checkpoint_id": checkpoint_id,
                        "path": f"{args.checkpoint_dir}/{checkpoint_id}",
                        "step": step,
                    },
                )
                _post(coord, f"/v1/jobs/{job_id}/checkpoints/{checkpoint_id}/commit", {})
            if coord:
                _post(coord, f"/v1/ranks/{rank}/heartbeat", {"job_id": job_id, "step": step})
    print(f"rank {rank} complete", flush=True)


if __name__ == "__main__":
    main()
