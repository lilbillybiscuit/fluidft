from __future__ import annotations

import argparse
import json
import os
import time
from datetime import timedelta

import torch
import torch.nn as nn
from torch import optim
from torch.distributed.elastic.multiprocessing.errors import record
from torchft import DistributedDataParallel, Manager, Optimizer, ProcessGroupGloo, ProcessGroupNCCL
from torchft.checkpointing.pg_transport import PGTransport

try:
    from examples.real_bench_common import (
        EventWriter,
        FileUtilSampler,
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


@record
def main():
    args = _parse_args()
    with open(args.config) as fh:
        cfg = RunCfg(**json.load(fh))

    rank = int(os.environ["REPLICA_GROUP_ID"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(0)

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
    base_optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    param_bytes = model_param_bytes(model)

    def load_state_dict(state_dict):
        model.module.load_state_dict(state_dict["model"])
        base_optimizer.load_state_dict(state_dict["optim"])

    def state_dict():
        return {
            "model": model.module.state_dict(),
            "optim": base_optimizer.state_dict(),
        }

    if device == "cuda":
        pg = ProcessGroupNCCL(timeout=timedelta(seconds=30))
        transport = PGTransport(pg, timeout=timedelta(seconds=10), device="cuda")
    else:
        pg = ProcessGroupGloo(timeout=timedelta(seconds=5))
        transport = None

    manager = Manager(
        pg=pg,
        min_replica_size=max(1, cfg.world_size - 1),
        load_state_dict=load_state_dict,
        state_dict=state_dict,
        replica_id=f"fluidft_bench_{rank}",
        timeout=timedelta(seconds=30),
        checkpoint_transport=transport,
    )
    model = DistributedDataParallel(manager, model)
    optimizer = Optimizer(manager, base_optimizer)

    writer.write(
        {"event": "resume", "rank": rank, "step": manager.current_step(), "t": time.time()}
    )

    total_steps = total_train_steps(cfg)
    peak_mem_pre_fault = 0
    target_fault_step = first_fault_step(cfg)

    try:
        while manager.current_step() < total_steps:
            current_step = manager.current_step()
            atomic_write_json(
                status_path(args.work_dir, rank),
                {
                    "rank": rank,
                    "pid": os.getpid(),
                    "current_step": current_step,
                    "t": time.time(),
                },
            )

            x, y = make_model_batch(model.module, rank, device, cfg.batch)
            t0 = time.time()
            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            optimizer.step()
            if device == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t0

            next_step = manager.current_step()
            if next_step <= current_step:
                continue

            committed_step = next_step - 1
            if device == "cuda" and peak_mem_pre_fault == 0 and next_step >= target_fault_step:
                peak_mem_pre_fault = torch.cuda.max_memory_allocated(0)

            writer.write(
                {
                    "event": "step",
                    "rank": rank,
                    "step": committed_step,
                    "dt_s": dt,
                    "loss": float(loss.detach().cpu().item()),
                    "t": time.time(),
                    "current_step": next_step,
                }
            )
            atomic_write_json(
                status_path(args.work_dir, rank),
                {
                    "rank": rank,
                    "pid": os.getpid(),
                    "current_step": next_step,
                    "t": time.time(),
                },
            )
    finally:
        if util_sampler is not None:
            util_sampler.stop()
        peak_mem_total = torch.cuda.max_memory_allocated(0) if device == "cuda" else 0
        writer.write(
            {
                "event": "final",
                "rank": rank,
                "t": time.time(),
                "param_bytes": param_bytes,
                "peak_mem_pre_fault": peak_mem_pre_fault,
                "peak_mem_total": peak_mem_total,
            }
        )


if __name__ == "__main__":
    main()
