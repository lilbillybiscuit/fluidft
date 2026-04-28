"""Plain Qwen2.5-0.5B GSM8K SFT with no fault tolerance.

Run:
  torchrun --standalone --nproc-per-node=2 \
      examples/pytorch/08_qwen_baseline.py --steps 20
"""

from __future__ import annotations

import argparse
import time

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from qwen_sft_common import (
    LR,
    add_common_args,
    emit_control_event,
    init_runtime,
    load_model_and_data,
    make_batch,
    make_control_client,
    maybe_kill_for_fault,
    rank0_print,
    report_step,
    shutdown_dist,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rank, local_rank, world, device = init_runtime()
    control = make_control_client(args)
    started = time.time()
    try:
        emit_control_event(
            control,
            "trainer_ready",
            rank=rank,
            framework="baseline_ddp",
            world=world,
        )
        model, data = load_model_and_data(args, rank, device)
        ddp_model = DDP(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
        )
        optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=LR)

        for step in range(args.steps):
            maybe_kill_for_fault(args, rank, step)
            batch = make_batch(
                data,
                rank=rank,
                world=world,
                step=step,
                batch_per_rank=args.batch_per_rank,
                device=device,
            )
            optimizer.zero_grad(set_to_none=True)
            loss = ddp_model(**batch).loss
            loss.backward()
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            report_step(
                control,
                framework="baseline_ddp",
                rank=rank,
                world=world,
                step=step,
                loss=loss,
            )
            rank0_print(rank, f"baseline step={step} loss={float(loss.detach().cpu()):.4f}")

        emit_control_event(
            control,
            "trainer_complete",
            rank=rank,
            framework="baseline_ddp",
            elapsed=time.time() - started,
        )
        rank0_print(rank, f"baseline done in {time.time() - started:.1f}s")
    finally:
        shutdown_dist()


if __name__ == "__main__":
    main()
