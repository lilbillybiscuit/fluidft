from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import nvidia_resiliency_ext.fault_tolerance as ft
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

try:
    from examples.real_bench_common import (
        EventWriter,
        FileUtilSampler,
        LR,
        RunCfg,
        SEED,
        atomic_write_json,
        event_path,
        first_fault_step,
        make_model,
        make_model_batch,
        model_param_bytes,
        status_path,
        total_train_steps,
    )
except ModuleNotFoundError:
    from real_bench_common import (
        EventWriter,
        FileUtilSampler,
        LR,
        RunCfg,
        SEED,
        atomic_write_json,
        event_path,
        first_fault_step,
        make_model,
        make_model_batch,
        model_param_bytes,
        status_path,
        total_train_steps,
    )


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--work-dir", required=True)
    return parser.parse_args()


def _checkpoint_path(work_dir: str | Path) -> Path:
    return Path(work_dir) / "nvrx_checkpoint.pt"


def main():
    args = _parse_args()
    with open(args.config) as fh:
        cfg = RunCfg(**json.load(fh))

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_device(local_rank)
        torch.cuda.reset_peak_memory_stats(local_rank)

    backend = "nccl" if device == "cuda" else "gloo"
    if device == "cuda":
        dist.init_process_group(backend=backend, device_id=torch.device(f"cuda:{local_rank}"))
    else:
        dist.init_process_group(backend=backend)

    writer = EventWriter(event_path(args.work_dir, rank))
    atomic_write_json(
        status_path(args.work_dir, rank),
        {"rank": rank, "pid": os.getpid(), "current_step": 0, "t": time.time()},
    )
    writer.write({"event": "pid", "rank": rank, "pid": os.getpid(), "t": time.time()})

    util_sampler = None
    if cfg.sample_util and rank == 0:
        util_sampler = FileUtilSampler(writer=writer, rank=rank)
        util_sampler.start()

    torch.manual_seed(SEED)
    model = make_model(cfg.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    param_bytes = model_param_bytes(model)
    ckpt_path = _checkpoint_path(args.work_dir)

    start_step = 0
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["next_step"])

    model = DDP(model, device_ids=[local_rank] if device == "cuda" else None)
    writer.write(
        {
            "event": "resume",
            "rank": rank,
            "step": start_step,
            "checkpoint_step": start_step,
            "t": time.time(),
        }
    )
    atomic_write_json(
        status_path(args.work_dir, rank),
        {"rank": rank, "pid": os.getpid(), "current_step": start_step, "t": time.time()},
    )

    ft_client = ft.RankMonitorClient()
    ft_client.init_workload_monitoring()

    total_steps = total_train_steps(cfg)
    peak_mem_pre_fault = 0
    target_fault_step = first_fault_step(cfg)

    try:
        for step in range(start_step, total_steps):
            atomic_write_json(
                status_path(args.work_dir, rank),
                {"rank": rank, "pid": os.getpid(), "current_step": step, "t": time.time()},
            )

            x, y = make_model_batch(model.module, rank, device, cfg.batch)
            t0 = time.time()
            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            optimizer.step()
            ft_client.send_heartbeat()
            if device == "cuda":
                torch.cuda.synchronize(local_rank)
            dt = time.time() - t0

            if device == "cuda" and peak_mem_pre_fault == 0 and (step + 1) >= target_fault_step:
                peak_mem_pre_fault = torch.cuda.max_memory_allocated(local_rank)

            writer.write(
                {
                    "event": "step",
                    "rank": rank,
                    "step": step,
                    "dt_s": dt,
                    "loss": float(loss.detach().cpu().item()),
                    "t": time.time(),
                    "current_step": step + 1,
                }
            )

            if (step + 1) % cfg.ckpt_every == 0 or (step + 1) == total_steps:
                dist.barrier()
                if rank == 0:
                    tmp_path = ckpt_path.with_suffix(".tmp")
                    torch.save(
                        {
                            "model": model.module.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "next_step": step + 1,
                        },
                        tmp_path,
                    )
                    tmp_path.replace(ckpt_path)
                    writer.write(
                        {
                            "event": "checkpoint",
                            "rank": rank,
                            "step": step + 1,
                            "t": time.time(),
                        }
                    )
                dist.barrier()

            atomic_write_json(
                status_path(args.work_dir, rank),
                {
                    "rank": rank,
                    "pid": os.getpid(),
                    "current_step": step + 1,
                    "t": time.time(),
                },
            )
    finally:
        if util_sampler is not None:
            util_sampler.stop()
        peak_mem_total = torch.cuda.max_memory_allocated(local_rank) if device == "cuda" else 0
        writer.write(
            {
                "event": "final",
                "rank": rank,
                "t": time.time(),
                "param_bytes": param_bytes,
                "peak_mem_pre_fault": peak_mem_pre_fault,
                "peak_mem_total": peak_mem_total,
                "active_world_after": cfg.world_size,
            }
        )
        try:
            ft_client.shutdown_workload_monitoring()
        except Exception:
            pass
        try:
            dist.destroy_process_group()
        except Exception:
            pass


if __name__ == "__main__":
    main()
