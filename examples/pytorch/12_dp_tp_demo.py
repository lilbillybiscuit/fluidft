"""Small DP x TP training demo for FluidFT benchmark plumbing.

This is intentionally compact and dependency-light. It demonstrates the
separation we want:

* PyTorch DDP owns data-parallel gradient synchronization on each TP shard.
* The model owns tensor-parallel collectives inside forward.
* FluidFT benchmark tooling can wrap this process and inject future layout
  transitions without changing the user training loop structure.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP


class _TPAllReduceSum(torch.autograd.Function):
    """Autograd-visible TP sum used by the row-parallel projection."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, group) -> torch.Tensor:
        out = x.clone()
        dist.all_reduce(out, group=group)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        # d(sum_i x_i) / d x_i is identity. Each TP rank computes the same loss
        # on the same DP sample, so summing gradients here would over-scale.
        return grad_output, None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dp", type=int, default=2)
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--jsonl", default=None)
    return parser.parse_args()


def _make_groups(dp: int, tp: int, rank: int):
    tp_groups = []
    dp_groups = []
    for dp_i in range(dp):
        ranks = [dp_i * tp + tp_i for tp_i in range(tp)]
        group = dist.new_group(ranks=ranks, backend="nccl")
        tp_groups.append(group)
    for tp_i in range(tp):
        ranks = [dp_i * tp + tp_i for dp_i in range(dp)]
        group = dist.new_group(ranks=ranks, backend="nccl")
        dp_groups.append(group)
    return tp_groups[rank // tp], dp_groups[rank % tp]


class TensorParallelMLP(nn.Module):
    def __init__(self, hidden: int, tp: int, tp_group):
        super().__init__()
        if hidden % tp != 0:
            raise ValueError(f"hidden={hidden} must be divisible by tp={tp}")
        self.hidden = hidden
        self.tp = tp
        self.tp_group = tp_group
        width = hidden // tp
        self.w1 = nn.Parameter(torch.empty(width, hidden))
        self.b1 = nn.Parameter(torch.zeros(width))
        self.w2 = nn.Parameter(torch.empty(hidden, width))
        self.b2 = nn.Parameter(torch.zeros(hidden))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.w1)
        nn.init.xavier_uniform_(self.w2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local = torch.nn.functional.gelu(torch.nn.functional.linear(x, self.w1, self.b1))
        out = torch.nn.functional.linear(local, self.w2, None)
        return _TPAllReduceSum.apply(out, self.tp_group) + self.b2


def _write_jsonl(path: str | None, payload: dict) -> None:
    if path is None:
        return
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as fh:
        fh.write(json.dumps(payload, sort_keys=True) + "\n")


def main() -> None:
    args = parse_args()
    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
    world = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1")))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["LOCAL_RANK"] = str(local_rank)
    if world != args.dp * args.tp:
        raise SystemExit(f"WORLD_SIZE={world} must equal dp*tp={args.dp * args.tp}")

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", device_id=device)

    tp_group, dp_group = _make_groups(args.dp, args.tp, rank)
    dp_rank = rank // args.tp
    tp_rank = rank % args.tp

    torch.manual_seed(1234 + tp_rank)
    model = TensorParallelMLP(args.hidden, args.tp, tp_group).to(device)
    ddp = DDP(model, process_group=dp_group, device_ids=[local_rank])
    opt = torch.optim.AdamW(ddp.parameters(), lr=args.lr)

    start = time.time()
    for step in range(args.steps):
        gen = torch.Generator(device=device).manual_seed(9000 + step * args.dp + dp_rank)
        x = torch.randn(args.batch, args.hidden, generator=gen, device=device)
        target = torch.sin(x)
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(ddp(x), target)
        loss.backward()
        opt.step()
        torch.cuda.synchronize(device)
        if rank == 0:
            elapsed = time.time() - start
            row = {
                "event": "metric_step",
                "rank": rank,
                "step": step,
                "loss": float(loss.detach().cpu()),
                "elapsed_s": elapsed,
                "dp": args.dp,
                "tp": args.tp,
                "hidden": args.hidden,
            }
            print(json.dumps(row, sort_keys=True), flush=True)
            _write_jsonl(args.jsonl, row)

    if rank == 0:
        _write_jsonl(
            args.jsonl,
            {
                "event": "complete",
                "rank": rank,
                "steps": args.steps,
                "elapsed_s": time.time() - start,
                "dp": args.dp,
                "tp": args.tp,
            },
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
