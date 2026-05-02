"""Session-driven in-process FluidFT chaos trainer.

This is the successor to ``run_rank_inproc.py``: the NCCL watchdog callback
signals the FluidSession, and the main training loop lets ``sess.run`` handle
the recovery request instead of exiting with code 75 for cohort relaunch.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import threading
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed._fluidft as ft

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "3way"))

import fluidft as fluid  # noqa: E402
from common import SEED, append_event, build_model_and_loader, cuda_set_device  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--ckpt-every", type=int, default=4)
    parser.add_argument("--recovery-max-attempts", type=int, default=10)
    return parser.parse_args()


_seam_fired = threading.Event()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    pid_dir = out_dir / "pids"
    pid_dir.mkdir(parents=True, exist_ok=True)

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    (pid_dir / f"rank_{rank}.pid").write_text(str(os.getpid()))
    events_path = out_dir / f"rank_{rank}.jsonl"
    append_event(events_path, {"event": "boot", "rank": rank, "world": world, "pid": os.getpid()})

    device = cuda_set_device(local_rank)
    torch.manual_seed(SEED)
    backend = "nccl" if device.startswith("cuda") else "gloo"
    dist.init_process_group(backend=backend, timeout=datetime.timedelta(seconds=10))

    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.DropStructuralUnit, fluid.Allow.Reshard])
    sess = fluid.session(policy=policy, backend="pytorch", job_name="chaos_inproc")
    sess._objects["world_size"] = world
    sess._objects["old_process_group"] = dist.group.WORLD

    def _on_collective_error(pg_desc: str, seq: int):
        event = {
            "event": "fluidft_seam_fired",
            "pg_desc": pg_desc,
            "seq": int(seq),
            "rank": rank,
            "ts": time.time(),
        }
        try:
            with events_path.open("a") as handle:
                handle.write(json.dumps(event) + "\n")
        except Exception:
            pass
        _seam_fired.set()
        return ft.HandledMode.SWALLOW

    ft.set_exception_callback(_on_collective_error)
    append_event(events_path, {"event": "fluidft_seam_armed"})

    model, optim, loader, _ = build_model_and_loader(device=device, rank=rank, world=world)
    model, optim, _scheduler, loader = sess.prepare_ddp(model=model, optimizer=optim, dataloader=loader)
    sess.register_state(model=model, optim=optim, loader=loader)
    append_event(events_path, {"event": "model_ready"})

    losses: list[float] = []

    def train(train_sess, _mesh, *, model, optim, loader, start_step, end_step):
        batches = iter(loader)
        for step in range(start_step, end_step):
            with train_sess.boundary("train_step", step=step):
                try:
                    batch = next(batches)
                except StopIteration:
                    batches = iter(loader)
                    batch = next(batches)
                batch = {key: value.to(device) for key, value in batch.items()}
                t0 = time.time()
                optim.zero_grad(set_to_none=True)
                out = model(**batch)
                out.loss.backward()
                optim.step()
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                loss = float(out.loss.detach().cpu())
                losses.append(loss)
                append_event(
                    events_path,
                    {"event": "step_committed", "step": step, "loss": loss, "wall_s": time.time() - t0},
                )
                if (step + 1) % args.ckpt_every == 0 and rank == 0:
                    (out_dir / "ckpt_step.json").write_text(json.dumps({"step": step + 1}))
        return {"steps": len(losses)}

    exit_for_restart = False
    try:
        sess.run(train, total_steps=args.steps, recovery_max_attempts=args.recovery_max_attempts)
    except Exception as exc:
        append_event(events_path, {"event": "fatal", "err": repr(exc)[:500]})
        exit_for_restart = True
        raise
    finally:
        ft.clear_exception_callback()
        try:
            dist.destroy_process_group()
        except Exception:
            pass
        append_event(
            events_path,
            {
                "event": "exit",
                "completed_steps": len(losses),
                "exit_for_restart": exit_for_restart,
                "seam_fired": _seam_fired.is_set(),
            },
        )


if __name__ == "__main__":
    main()
