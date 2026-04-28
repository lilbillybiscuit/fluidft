"""TorchFT DP x TP benchmark.

Each node is one TorchFT replica group (`dp`), and each replica group contains
`tp` local tensor-parallel ranks. A shared lighthouse coordinates the replica
groups; a per-node TCPStore coordinates local TP ranks for TorchFT Manager.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn

from fluidft.backend.runtime import BoundaryPhase
from fluidft.control import ControlClient


class _TPAllReduceSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, group) -> torch.Tensor:
        out = x.clone()
        dist.all_reduce(out, group=group)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


class TensorParallelMLP(nn.Module):
    def __init__(self, hidden: int, tp: int, tp_group) -> None:
        super().__init__()
        if hidden % tp != 0:
            raise ValueError(f"hidden={hidden} must be divisible by tp={tp}")
        width = hidden // tp
        self.tp_group = tp_group
        self.w1 = nn.Parameter(torch.empty(width, hidden))
        self.b1 = nn.Parameter(torch.zeros(width))
        self.w2 = nn.Parameter(torch.empty(hidden, width))
        self.b2 = nn.Parameter(torch.zeros(hidden))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local = torch.nn.functional.gelu(torch.nn.functional.linear(x, self.w1, self.b1))
        out = torch.nn.functional.linear(local, self.w2, None)
        return _TPAllReduceSum.apply(out, self.tp_group) + self.b2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dp", type=int, default=3)
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-replicas", type=int, default=2)
    parser.add_argument("--manager-timeout-seconds", type=float, default=300)
    parser.add_argument("--control-url", default=None)
    parser.add_argument("--run-id", default="dp-tp-torchft")
    parser.add_argument("--jsonl", default=None)
    return parser.parse_args()


def _write_jsonl(path: str | None, payload: dict) -> None:
    if path is None:
        return
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as fh:
        fh.write(json.dumps(payload, sort_keys=True) + "\n")


def _tp_group(dp: int, tp: int, rank: int):
    groups = []
    for dp_i in range(dp):
        groups.append(dist.new_group([dp_i * tp + tp_i for tp_i in range(tp)]))
    return groups[rank // tp]


def _load_initial_shard(model: TensorParallelMLP, *, hidden: int, tp: int, tp_rank: int, device: torch.device) -> None:
    gen = torch.Generator(device=device).manual_seed(1234)
    full_w1 = torch.empty(hidden, hidden, device=device)
    full_w2 = torch.empty(hidden, hidden, device=device)
    nn.init.xavier_uniform_(full_w1, generator=gen)
    nn.init.xavier_uniform_(full_w2, generator=gen)
    width = hidden // tp
    start = tp_rank * width
    stop = start + width
    with torch.no_grad():
        model.w1.copy_(full_w1[start:stop, :])
        model.b1.zero_()
        model.w2.copy_(full_w2[:, start:stop])
        model.b2.zero_()


def main() -> None:
    args = parse_args()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world != args.dp * args.tp:
        raise SystemExit(f"WORLD_SIZE={world} must equal dp*tp={args.dp * args.tp}")
    if "TORCHFT_LIGHTHOUSE" not in os.environ:
        raise RuntimeError("set TORCHFT_LIGHTHOUSE")

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", device_id=device)
    tp_group = _tp_group(args.dp, args.tp, rank)
    dp_rank = rank // args.tp
    tp_rank = rank % args.tp

    # TorchFT Manager expects one store per replica group. Rank 0 of the local
    # TP group hosts the store; all local TP ranks connect to it.
    store_port = int(os.environ.get("TORCHFT_GROUP_STORE_BASE", "47000")) + dp_rank
    store_server = None
    if tp_rank == 0:
        store_server = dist.TCPStore(
            host_name="0.0.0.0",
            port=store_port,
            is_master=True,
            wait_for_workers=False,
            timeout=timedelta(seconds=args.manager_timeout_seconds),
        )
    dist.barrier(group=tp_group)

    from torchft import DistributedDataParallel, Manager, Optimizer
    from torchft.process_group import ProcessGroupBabyNCCL

    control = ControlClient(args.control_url, run_id=args.run_id)
    base_model = TensorParallelMLP(args.hidden, args.tp, tp_group).to(device)
    _load_initial_shard(base_model, hidden=args.hidden, tp=args.tp, tp_rank=tp_rank, device=device)
    base_optimizer = torch.optim.AdamW(base_model.parameters(), lr=args.lr)

    def load_state_dict(state_dict):
        base_model.load_state_dict(state_dict["model"])
        base_optimizer.load_state_dict(state_dict["optimizer"])

    def state_dict():
        return {"model": base_model.state_dict(), "optimizer": base_optimizer.state_dict()}

    manager = Manager(
        pg=ProcessGroupBabyNCCL(timeout=args.manager_timeout_seconds),
        min_replica_size=args.min_replicas,
        port=int(os.environ.get("MANAGER_BASE_PORT", "29600")) + dp_rank,
        load_state_dict=load_state_dict,
        state_dict=state_dict,
        rank=tp_rank,
        world_size=args.tp,
        store_addr=socket.gethostname(),
        store_port=store_port,
        lighthouse_addr=os.environ["TORCHFT_LIGHTHOUSE"],
        replica_id=f"torchft_dptp_{dp_rank}",
        timeout=timedelta(seconds=args.manager_timeout_seconds),
    )
    model = DistributedDataParallel(manager, base_model, device_ids=[local_rank])
    optimizer = Optimizer(manager, base_optimizer)
    control.event(
        "trainer_ready",
        rank=rank,
        framework="torchft_dptp",
        world=world,
        dp=args.dp,
        tp=args.tp,
        dp_rank=dp_rank,
        tp_rank=tp_rank,
    )

    start = time.time()
    while manager.current_step() < args.steps:
        step = manager.current_step()
        boundary_id = f"step-{step}"
        control.boundary_phase(
            rank=rank,
            framework="torchft_dptp",
            phase=BoundaryPhase.READY,
            boundary_id=boundary_id,
            step=step,
        )
        gen = torch.Generator(device=device).manual_seed(9000 + step * args.dp + dp_rank)
        x = torch.randn(args.batch, args.hidden, generator=gen, device=device)
        target = torch.sin(x)
        optimizer.zero_grad(set_to_none=True)
        control.boundary_phase(
            rank=rank,
            framework="torchft_dptp",
            phase=BoundaryPhase.FORWARD,
            boundary_id=boundary_id,
            step=step,
        )
        loss = torch.nn.functional.mse_loss(model(x), target)
        control.boundary_phase(
            rank=rank,
            framework="torchft_dptp",
            phase=BoundaryPhase.BACKWARD,
            boundary_id=boundary_id,
            step=step,
        )
        loss.backward()
        control.boundary_phase(
            rank=rank,
            framework="torchft_dptp",
            phase=BoundaryPhase.OPTIMIZER_STEP,
            boundary_id=boundary_id,
            step=step,
        )
        optimizer.step()
        torch.cuda.synchronize(device)
        control.boundary_phase(
            rank=rank,
            framework="torchft_dptp",
            phase=BoundaryPhase.COMMITTED,
            boundary_id=boundary_id,
            step=step,
        )
        if rank == 0:
            row = {
                "event": "metric_step",
                "framework": "torchft_dptp",
                "rank": rank,
                "step": step,
                "manager_step": manager.current_step(),
                "loss": float(loss.detach().cpu()),
                "elapsed_s": time.time() - start,
                "dp": args.dp,
                "tp": args.tp,
                "hidden": args.hidden,
            }
            print(json.dumps(row, sort_keys=True), flush=True)
            _write_jsonl(args.jsonl, row)
            control.event("metric_step", **row)

    if rank == 0:
        row = {
            "event": "complete",
            "framework": "torchft_dptp",
            "rank": rank,
            "steps": args.steps,
            "elapsed_s": time.time() - start,
            "dp": args.dp,
            "tp": args.tp,
        }
        _write_jsonl(args.jsonl, row)
        control.event("trainer_complete", **row)
    manager.shutdown()
    dist.destroy_process_group()
    del store_server


if __name__ == "__main__":
    main()
