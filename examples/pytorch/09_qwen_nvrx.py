"""Qwen2.5-0.5B GSM8K SFT with NVRx-style restart checkpoints.

Run under NVIDIA Resiliency Extension's launcher:

  ft_launcher --standalone --nnodes=1 --nproc-per-node=2 --max-restarts=3 \
      examples/pytorch/09_qwen_nvrx.py --steps 20 \
      --inject-fault-step 5 --fault-rank 1
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from qwen_sft_common import (
    LR,
    add_common_args,
    emit_control_event,
    init_runtime,
    load_model_and_data,
    load_restart_checkpoint,
    make_batch,
    make_control_client,
    maybe_report_eval,
    maybe_kill_for_fault,
    rank0_print,
    report_step,
    save_restart_checkpoint,
    shutdown_dist,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--checkpoint-dir", default="/tmp/fluidft_qwen_nvrx_ckpt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rank, local_rank, world, device = init_runtime()
    control = make_control_client(args)
    nvrx_client = None
    started = time.time()
    try:
        from nvidia_resiliency_ext.fault_tolerance import RankMonitorClient

        model, data, eval_data = load_model_and_data(args, rank, device, with_eval=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
        ckpt_path = Path(args.checkpoint_dir) / "qwen_sft_restart.pt"
        start_step = load_restart_checkpoint(
            ckpt_path,
            model=model,
            optimizer=optimizer,
            device=device,
        )
        rank0_print(rank, f"NVRx restart step={start_step}")

        ddp_model = DDP(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
        )
        nvrx_client = RankMonitorClient()
        nvrx_client.init_workload_monitoring()
        emit_control_event(
            control,
            "trainer_ready",
            rank=rank,
            framework="nvrx",
            world=world,
            restart_step=start_step,
        )

        for step in range(start_step, args.steps):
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
            nvrx_client.send_heartbeat()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            report_step(
                control,
                framework="nvrx",
                rank=rank,
                world=world,
                step=step,
                loss=loss,
            )
            maybe_report_eval(
                control,
                framework="nvrx",
                rank=rank,
                world=world,
                step=step,
                model=ddp_model,
                eval_tensors=eval_data,
                batch_per_rank=args.batch_per_rank,
                device=device,
                eval_every=args.eval_every,
            )
            rank0_print(rank, f"nvrx step={step} loss={float(loss.detach().cpu()):.4f}")

            if (step + 1) % args.checkpoint_every == 0 or step + 1 == args.steps:
                save_restart_checkpoint(
                    ckpt_path,
                    rank=rank,
                    step=step,
                    model=model,
                    optimizer=optimizer,
                )

        emit_control_event(
            control,
            "trainer_complete",
            rank=rank,
            framework="nvrx",
            elapsed=time.time() - started,
        )
        rank0_print(rank, f"NVRx done in {time.time() - started:.1f}s")
    finally:
        if nvrx_client is not None:
            try:
                nvrx_client.shutdown_workload_monitoring()
            except Exception:
                pass
        shutdown_dist()


if __name__ == "__main__":
    main()
