"""Validate tagged-parameter TP resharding on a real distributed job.

The script starts with a DP x TP layout, gathers full logical tensors inside
each TP group, drops high TP positions, applies the gathered state to a
smaller TP layout, and verifies that model and AdamW state slices are exact.
It emits JSONL rows that the benchmark report script can turn into graphs.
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

from fluidft.backend.torch.ops import (
    apply_sharded_state,
    gather_sharded_state,
    shard_offsets,
    shard_sizes,
)


class TaggedTPBlock(nn.Module):
    def __init__(self, hidden: int, local_width: int):
        super().__init__()
        self.w_col = nn.Parameter(torch.empty(local_width, hidden))
        self.w_col._fluidft_shard_axis = 0
        self.w_row = nn.Parameter(torch.empty(hidden, local_width))
        self.w_row._fluidft_shard_axis = 1
        self.bias = nn.Parameter(torch.zeros(hidden))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dp", type=int, default=2)
    parser.add_argument("--tp-before", type=int, default=2)
    parser.add_argument("--tp-after", type=int, default=1)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--post-steps", type=int, default=4)
    parser.add_argument("--jsonl", default=None)
    return parser.parse_args()


def _write_jsonl(path: str | None, payload: dict) -> None:
    if path is None:
        return
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as fh:
        fh.write(json.dumps(payload, sort_keys=True) + "\n")


def _make_tp_groups(dp: int, tp: int, rank: int):
    groups = []
    for dp_i in range(dp):
        ranks = [dp_i * tp + tp_i for tp_i in range(tp)]
        groups.append(dist.new_group(ranks=ranks, backend="nccl"))
    return groups[rank // tp]


def _init_old_model(hidden: int, tp_before: int, tp_rank: int, device: torch.device):
    sizes = shard_sizes(hidden, tp_before)
    offs = shard_offsets(sizes)
    model = TaggedTPBlock(hidden, sizes[tp_rank]).to(device)
    gen = torch.Generator(device=device).manual_seed(12345)
    full_col = torch.randn(hidden, hidden, generator=gen, device=device)
    full_row = torch.randn(hidden, hidden, generator=gen, device=device)
    model.w_col.data.copy_(full_col[offs[tp_rank]:offs[tp_rank] + sizes[tp_rank]])
    model.w_row.data.copy_(full_row[:, offs[tp_rank]:offs[tp_rank] + sizes[tp_rank]])
    model.bias.data.copy_(torch.linspace(0, 1, hidden, device=device))
    return model


def _populate_adamw(model: nn.Module) -> torch.optim.Optimizer:
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = sum(p.float().sum() for p in model.parameters())
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    return opt


def main() -> None:
    args = parse_args()
    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
    world = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1")))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["LOCAL_RANK"] = str(local_rank)
    expected_world = args.dp * args.tp_before
    if world != expected_world:
        raise SystemExit(f"WORLD_SIZE={world} must equal dp*tp_before={expected_world}")
    if args.tp_after >= args.tp_before:
        raise SystemExit("--tp-after must be smaller than --tp-before")

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", device_id=device)

    dp_rank = rank // args.tp_before
    tp_rank = rank % args.tp_before
    old_tp_pg = _make_tp_groups(args.dp, args.tp_before, rank)

    old_model = _init_old_model(args.hidden, args.tp_before, tp_rank, device)
    old_opt = _populate_adamw(old_model)

    t0 = time.perf_counter()
    staged = gather_sharded_state(model=old_model, optimizer=old_opt, tp_pg=old_tp_pg)
    gather_s = time.perf_counter() - t0

    survivor = tp_rank < args.tp_after
    if not survivor:
        _write_jsonl(
            args.jsonl,
            {
                "event": "reshard_rank",
                "rank": rank,
                "dropped": True,
                "dp_rank": dp_rank,
                "tp_rank_before": tp_rank,
                "gather_s": gather_s,
            },
        )
        dist.destroy_process_group()
        return

    new_sizes = shard_sizes(args.hidden, args.tp_after)
    new_offsets = shard_offsets(new_sizes)
    new_model = TaggedTPBlock(args.hidden, new_sizes[tp_rank]).to(device)
    new_opt = torch.optim.AdamW(new_model.parameters(), lr=1e-3)

    t1 = time.perf_counter()
    stats = apply_sharded_state(
        model=new_model,
        optimizer=new_opt,
        staged=staged,
        new_tp_size=args.tp_after,
        new_tp_rank=tp_rank,
    )
    apply_s = time.perf_counter() - t1

    col_slice = slice(new_offsets[tp_rank], new_offsets[tp_rank] + new_sizes[tp_rank])
    row_slice = (slice(None), col_slice)
    col_diff = float((new_model.w_col.detach().cpu() - staged[0]["W"][col_slice]).abs().max())
    row_diff = float((new_model.w_row.detach().cpu() - staged[1]["W"][row_slice]).abs().max())
    bias_diff = float((new_model.bias.detach().cpu() - staged[2]["W"]).abs().max())
    opt_diff = float(
        (
            new_opt.state[new_model.w_col]["exp_avg"].detach().cpu()
            - staged[0]["m"][col_slice]
        ).abs().max()
    )

    post_losses = []
    for step in range(args.post_steps):
        gen = torch.Generator(device=device).manual_seed(7000 + step + dp_rank)
        x = torch.randn(8, args.hidden, generator=gen, device=device)
        local = torch.nn.functional.gelu(torch.nn.functional.linear(x, new_model.w_col))
        y = torch.nn.functional.linear(local, new_model.w_row, None) + new_model.bias
        loss = y.float().pow(2).mean()
        loss.backward()
        new_opt.step()
        new_opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        post_losses.append(float(loss.detach().cpu()))

    row = {
        "event": "reshard_rank",
        "rank": rank,
        "dropped": False,
        "dp_rank": dp_rank,
        "tp_rank_before": tp_rank,
        "tp_rank_after": tp_rank,
        "tp_before": args.tp_before,
        "tp_after": args.tp_after,
        "gather_s": gather_s,
        "apply_s": apply_s,
        "stats": stats,
        "col_max_diff": col_diff,
        "row_max_diff": row_diff,
        "bias_max_diff": bias_diff,
        "optimizer_max_diff": opt_diff,
        "post_losses": post_losses,
    }
    _write_jsonl(args.jsonl, row)
    print(json.dumps(row, sort_keys=True), flush=True)

    if any(v != 0.0 for v in (col_diff, row_diff, bias_diff, opt_diff)):
        raise SystemExit("reshard validation failed exactness checks")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
