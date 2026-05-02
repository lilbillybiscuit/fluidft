"""TorchFT trainer for the 3-way comparison (Qwen 7B + GSM8K)."""

from __future__ import annotations

import argparse
import datetime
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    SEED,
    RunResult,
    append_event,
    build_model_and_loader,
    cuda_set_device,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--world", type=int, required=True)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--lighthouse", required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    pid_dir = out_dir / "pids"
    pid_dir.mkdir(parents=True, exist_ok=True)
    rank = args.rank
    world = args.world
    (pid_dir / f"rank_{rank}.pid").write_text(str(os.getpid()))
    events = out_dir / f"rank_{rank}.jsonl"
    append_event(events, {"event": "boot", "rank": rank, "pid": os.getpid()})

    device = cuda_set_device(rank)
    torch.manual_seed(SEED)

    from torchft import (
        DistributedDataParallel as TFTDDP,
        Manager,
        Optimizer as TFTOptimizer,
        ProcessGroupBabyNCCL,
        ProcessGroupGloo,
    )

    model, base_optimizer, loader, tokenizer = build_model_and_loader(
        device=device, rank=rank, world=world,
    )
    append_event(events, {"event": "model_ready"})

    def state_dict() -> dict:
        return {"model": model.state_dict(), "optim": base_optimizer.state_dict()}

    def load_state_dict(sd: dict) -> None:
        model.load_state_dict(sd["model"])
        base_optimizer.load_state_dict(sd["optim"])

    if device.startswith("cuda"):
        pg = ProcessGroupBabyNCCL(timeout=datetime.timedelta(seconds=15))
    else:
        pg = ProcessGroupGloo(timeout=datetime.timedelta(seconds=10))

    os.environ["TORCHFT_LIGHTHOUSE"] = args.lighthouse
    # torchft 0.1.1: each replica's Manager opens an HTTP server on `port`.
    # Pick distinct ports per rank to avoid collisions on a single host.
    manager = Manager(
        pg=pg,
        min_replica_size=max(1, world - 1),
        load_state_dict=load_state_dict,
        state_dict=state_dict,
        replica_id=f"r{rank}",
        rank=0,
        world_size=1,
        timeout=datetime.timedelta(seconds=15),
        port=29511 + rank,
        lighthouse_addr=args.lighthouse,
        store_addr="127.0.0.1",
        store_port=30000 + rank,
    )
    model = TFTDDP(manager, model)
    optimizer = TFTOptimizer(manager, base_optimizer)

    result = RunResult(framework="torchft", target_steps=args.steps)
    losses: list[float] = []
    t_start = time.time()
    last_step = -1
    batches = iter(loader)

    try:
        while manager.current_step() < args.steps:
            step = manager.current_step()
            if step != last_step:
                append_event(events, {"event": "step_begin", "step": step})
                last_step = step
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
            optimizer.step()
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            committed = manager.current_step()
            if committed > step:
                losses.append(float(loss.detach().cpu()))
                append_event(events, {"event": "step_committed", "step": committed,
                                       "loss": losses[-1], "wall_s": time.time() - t_step})
        result.completed_steps = manager.current_step()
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


if __name__ == "__main__":
    main()
