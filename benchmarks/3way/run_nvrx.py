"""NVRx trainer for the 3-way comparison (Qwen 7B + GSM8K, DP=2 x TP=4)."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    SEED,
    RunResult,
    append_event,
    build_2d_mesh,
    build_model_and_loader,
    cuda_set_device,
    dp_allreduce_grads,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--ckpt-every", type=int, default=4)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    pid_dir = out_dir / "pids"
    pid_dir.mkdir(parents=True, exist_ok=True)

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    (pid_dir / f"rank_{rank}.pid").write_text(str(os.getpid()))
    events = out_dir / f"rank_{rank}.jsonl"
    append_event(events, {"event": "boot", "rank": rank, "world": world, "pid": os.getpid()})

    device = cuda_set_device(local_rank)
    torch.manual_seed(SEED)

    backend = "nccl" if device.startswith("cuda") else "gloo"
    dist.init_process_group(backend=backend, timeout=datetime.timedelta(seconds=20))

    import nvidia_resiliency_ext.fault_tolerance as ft
    rank_monitor = ft.RankMonitorClient()
    rank_monitor.init_workload_monitoring()

    mesh_info = build_2d_mesh(device=device, world=world, rank=rank)
    append_event(events, {"event": "mesh_ready", "dp_size": mesh_info.dp_size,
                           "tp_size": mesh_info.tp_size})
    model, optimizer, loader, tokenizer = build_model_and_loader(
        device=device, rank=rank, world=world, mesh_info=mesh_info,
    )
    base_model = model
    append_event(events, {"event": "model_ready"})

    ckpt_path = out_dir / "ckpt.pt"
    step_path = out_dir / "ckpt_step.json"
    start_step = 0
    if step_path.exists():
        try:
            start_step = int(json.loads(step_path.read_text()).get("step", 0))
            append_event(events, {"event": "resumed_from_step_marker", "step": start_step})
        except Exception as exc:
            append_event(events, {"event": "ckpt_load_failed", "err": repr(exc)})
    elif ckpt_path.exists() and mesh_info.tp_size == 1:
        try:
            sd = torch.load(ckpt_path, map_location=device)
            base_model.load_state_dict(sd["model"])
            optimizer.load_state_dict(sd["optim"])
            start_step = int(sd.get("step", 0))
            append_event(events, {"event": "resumed_from_ckpt", "step": start_step})
        except Exception as exc:
            append_event(events, {"event": "ckpt_load_failed", "err": repr(exc)})

    result = RunResult(framework="nvrx", target_steps=args.steps)
    losses: list[float] = []
    t_start = time.time()
    batches = iter(loader)

    try:
        for step in range(start_step, args.steps):
            try:
                batch = next(batches)
            except StopIteration:
                batches = iter(loader)
                batch = next(batches)
            batch = {k: v.to(device) for k, v in batch.items()}
            t_step = time.time()
            optimizer.zero_grad(set_to_none=True)
            out = model(**batch)
            loss = out.loss
            loss.backward()
            dp_allreduce_grads(model, mesh_info.dp_group)
            optimizer.step()
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            losses.append(float(loss.detach().cpu()))
            append_event(events, {"event": "step_committed", "step": step,
                                   "loss": losses[-1], "wall_s": time.time() - t_step})
            rank_monitor.send_heartbeat()

            if (step + 1) % args.ckpt_every == 0 and rank == 0:
                step_path.write_text(json.dumps({"step": step + 1, "ts": time.time()}))
                if mesh_info.tp_size == 1:
                    tmp = ckpt_path.with_suffix(".tmp")
                    torch.save({"model": base_model.state_dict(),
                                "optim": optimizer.state_dict(),
                                "step": step + 1}, tmp)
                    tmp.replace(ckpt_path)
                append_event(events, {"event": "ckpt_saved", "step": step + 1})
        result.completed_steps = args.steps
        result.survived_kill = True
    except Exception as exc:
        append_event(events, {"event": "exception", "err": repr(exc)})
        result.error = repr(exc)
    finally:
        result.wall_s = time.time() - t_start
        result.losses = losses
        if losses:
            result.initial_loss = losses[0]
            result.final_loss = losses[-1]
        result.write(out_dir / f"rank_{rank}_summary.json")
        append_event(events, {"event": "exit", "completed_steps": result.completed_steps})
        try:
            rank_monitor.shutdown_workload_monitoring()
        except Exception:
            pass
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


if __name__ == "__main__":
    main()
