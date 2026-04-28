"""Qwen2.5-0.5B GSM8K SFT with TorchFT.

Run a lighthouse first:

  torchft_lighthouse --bind 127.0.0.1:29510 --min_replicas 1

Then run:

  TORCHFT_LIGHTHOUSE=http://127.0.0.1:29510 torchrun --standalone \
      --nproc-per-node=2 examples/pytorch/10_qwen_torchft.py \
      --steps 20 --inject-fault-step 5 --fault-rank 1
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import timedelta

import torch

from qwen_sft_common import (
    LR,
    add_common_args,
    emit_control_event,
    init_runtime,
    load_model_and_data,
    make_batch,
    make_control_client,
    maybe_report_eval,
    maybe_kill_for_fault,
    rank0_print,
    report_step,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--min-replicas", type=int, default=None)
    parser.add_argument("--manager-port", type=int, default=29511)
    parser.add_argument(
        "--manager-timeout-seconds",
        type=float,
        default=float(os.environ.get("TORCHFT_MANAGER_TIMEOUT_SECONDS", "300")),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rank, _local_rank, world, device = init_runtime(init_process_group=False)
    control = make_control_client(args)
    started = time.time()

    if "TORCHFT_LIGHTHOUSE" not in os.environ:
        raise RuntimeError("set TORCHFT_LIGHTHOUSE before running TorchFT mode")

    from torchft import DistributedDataParallel, Manager, Optimizer
    from torchft.process_group import ProcessGroupBabyNCCL, ProcessGroupGloo

    os.environ.setdefault("REPLICA_GROUP_ID", str(rank))
    os.environ.setdefault("NUM_REPLICA_GROUPS", str(world))

    base_model, data, eval_data = load_model_and_data(args, rank, device, with_eval=True)
    base_optimizer = torch.optim.AdamW(base_model.parameters(), lr=LR)

    def load_state_dict(state_dict):
        base_model.load_state_dict(state_dict["model"])
        base_optimizer.load_state_dict(state_dict["optimizer"])

    def state_dict():
        return {
            "model": base_model.state_dict(),
            "optimizer": base_optimizer.state_dict(),
        }

    if device.type == "cuda":
        pg = ProcessGroupBabyNCCL(timeout=args.manager_timeout_seconds)
    else:
        pg = ProcessGroupGloo()

    manager = Manager(
        pg=pg,
        min_replica_size=args.min_replicas or max(1, world - 1),
        port=args.manager_port,
        load_state_dict=load_state_dict,
        state_dict=state_dict,
        replica_id=f"qwen_torchft_{rank}",
        timeout=timedelta(seconds=args.manager_timeout_seconds),
    )
    model = DistributedDataParallel(manager, base_model)
    optimizer = Optimizer(manager, base_optimizer)
    emit_control_event(
        control,
        "trainer_ready",
        rank=rank,
        framework="torchft",
        world=world,
    )

    while manager.current_step() < args.steps:
        step = manager.current_step()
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
        loss = model(**batch).loss
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        report_step(
            control,
            framework="torchft",
            rank=rank,
            world=world,
            step=manager.current_step(),
            loss=loss,
        )
        maybe_report_eval(
            control,
            framework="torchft",
            rank=rank,
            world=world,
            step=step,
            model=model,
            eval_tensors=eval_data,
            batch_per_rank=args.batch_per_rank,
            device=device,
            eval_every=args.eval_every,
        )
        rank0_print(
            rank,
            f"torchft step={manager.current_step()} loss={float(loss.detach().cpu()):.4f}",
        )

    emit_control_event(
        control,
        "trainer_complete",
        rank=rank,
        framework="torchft",
        elapsed=time.time() - started,
    )
    rank0_print(rank, f"TorchFT done in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
