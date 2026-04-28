"""DP x TP training benchmark shaped like a FluidFT 2D mesh.

This is a topology validation benchmark: dp groups own data-parallel gradient
sync while tp groups own model-parallel forward collectives. It intentionally
uses a compact synthetic model so we can isolate runtime/launch behavior before
moving the topology into the Qwen harness.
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

from fluidft.backend.runtime import BoundaryPhase
from fluidft.backend.torch.ops import apply_sharded_state, shard_offsets, shard_sizes
from fluidft.control import ControlClient, RecoveryProposal
from fluidft.control.dptp_layout import DpTpGroup, DpTpLayout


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
    def __init__(self, hidden: int, tp_size: int, tp_rank: int, tp_group) -> None:
        super().__init__()
        width = shard_sizes(hidden, tp_size)[tp_rank]
        self.tp_group = tp_group
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.w1 = nn.Parameter(torch.empty(width, hidden))
        self.w1._fluidft_shard_axis = 0
        self.b1 = nn.Parameter(torch.zeros(width))
        self.b1._fluidft_shard_axis = 0
        self.w2 = nn.Parameter(torch.empty(hidden, width))
        self.w2._fluidft_shard_axis = 1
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
    parser.add_argument("--control-url", default=None)
    parser.add_argument("--run-id", default="dp-tp-fluidft")
    parser.add_argument("--jsonl", default=None)
    return parser.parse_args()


def _write_jsonl(path: str | None, payload: dict) -> None:
    if path is None:
        return
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as fh:
        fh.write(json.dumps(payload, sort_keys=True) + "\n")


def _new_tp_group(ranks: tuple[int, ...]):
    return dist.new_group(ranks=list(ranks), backend="nccl")


def _new_survivor_group(ranks: tuple[int, ...]):
    return dist.new_group(ranks=list(ranks), backend="gloo")


def _slice_full(tensor: torch.Tensor, *, axis: int | None, tp_size: int, tp_rank: int):
    if axis is None:
        return tensor
    sizes = shard_sizes(tensor.shape[axis], tp_size)
    offsets = shard_offsets(sizes)
    start = offsets[tp_rank]
    stop = start + sizes[tp_rank]
    slc = [slice(None)] * tensor.dim()
    slc[axis] = slice(start, stop)
    return tensor[tuple(slc)]


def _full_initial_state(hidden: int, device: torch.device) -> list[dict]:
    gen = torch.Generator(device=device).manual_seed(1234)
    full_w1 = torch.empty(hidden, hidden, device=device)
    full_w2 = torch.empty(hidden, hidden, device=device)
    nn.init.xavier_uniform_(full_w1, generator=gen)
    nn.init.xavier_uniform_(full_w2, generator=gen)
    return [
        {"kind": "shd", "W": full_w1.detach().cpu(), "m": None, "v": None, "step": None, "axis": 0, "unit": 1},
        {"kind": "shd", "W": torch.zeros(hidden), "m": None, "v": None, "step": None, "axis": 0, "unit": 1},
        {"kind": "shd", "W": full_w2.detach().cpu(), "m": None, "v": None, "step": None, "axis": 1, "unit": 1},
        {"kind": "rep", "W": torch.zeros(hidden), "m": None, "v": None, "step": None, "axis": None, "unit": 1},
    ]


def _build_model(
    *,
    hidden: int,
    group: DpTpGroup,
    rank: int,
    tp_group,
    device: torch.device,
    staged: list[dict],
    lr: float,
):
    tp_rank = group.ranks.index(rank)
    model = TensorParallelMLP(hidden, group.tp_size, tp_rank, tp_group).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    apply_sharded_state(
        model=model,
        optimizer=optimizer,
        staged=staged,
        new_tp_size=group.tp_size,
        new_tp_rank=tp_rank,
    )
    return model, optimizer


def _local_state_snapshot(model: nn.Module, optimizer: torch.optim.Optimizer, rank: int) -> dict:
    params = list(model.parameters())
    entries = []
    for param in params:
        opt_state = optimizer.state.get(param, {})
        axis = getattr(param, "_fluidft_shard_axis", None)
        entries.append(
            {
                "kind": "rep" if axis is None else "shd",
                "W": param.detach().cpu(),
                "m": opt_state.get("exp_avg").detach().cpu() if "exp_avg" in opt_state else None,
                "v": opt_state.get("exp_avg_sq").detach().cpu() if "exp_avg_sq" in opt_state else None,
                "step": opt_state.get("step").detach().cpu() if "step" in opt_state else None,
                "axis": axis,
                "unit": int(getattr(param, "_fluidft_shard_unit", 1)),
            }
        )
    return {"rank": rank, "entries": entries}


def _local_grad_snapshot(model: nn.Module, rank: int) -> dict:
    entries = []
    for param in model.parameters():
        axis = getattr(param, "_fluidft_shard_axis", None)
        grad = param.grad
        if grad is None:
            grad = torch.zeros_like(param)
        entries.append(
            {
                "kind": "rep" if axis is None else "shd",
                "W": grad.detach().cpu(),
                "axis": axis,
                "unit": int(getattr(param, "_fluidft_shard_unit", 1)),
            }
        )
    return {"rank": rank, "entries": entries}


def _collect_snapshots(local: dict, survivor_pg) -> dict[int, list[dict]]:
    gathered = [None for _ in range(dist.get_world_size(group=survivor_pg))]
    dist.all_gather_object(gathered, local, group=survivor_pg)
    return {int(item["rank"]): item["entries"] for item in gathered if item is not None}


def _assemble_full(entries_by_rank: dict[int, list[dict]], group: DpTpGroup) -> list[dict]:
    first = entries_by_rank[group.ranks[0]]
    staged = []
    for idx, first_entry in enumerate(first):
        if first_entry["kind"] == "rep":
            staged.append(
                {
                    "kind": "rep",
                    "W": first_entry["W"].clone(),
                    "m": first_entry.get("m"),
                    "v": first_entry.get("v"),
                    "step": first_entry.get("step"),
                    "axis": None,
                    "unit": 1,
                }
            )
            continue
        axis = int(first_entry["axis"])
        parts = [entries_by_rank[rank][idx] for rank in group.ranks]
        staged.append(
            {
                "kind": "shd",
                "W": torch.cat([part["W"] for part in parts], dim=axis),
                "m": torch.cat([part["m"] for part in parts], dim=axis)
                if parts[0].get("m") is not None
                else None,
                "v": torch.cat([part["v"] for part in parts], dim=axis)
                if parts[0].get("v") is not None
                else None,
                "step": first_entry.get("step"),
                "axis": axis,
                "unit": int(first_entry.get("unit", 1)),
            }
        )
    return staged


def _donor_group(layout: DpTpLayout) -> DpTpGroup:
    groups = sorted(layout.groups, key=lambda group: (-group.tp_size, group.dp_rank))
    if not groups or groups[0].tp_size == 0:
        raise RuntimeError("no live DPxTP donor group remains")
    return groups[0]


def _average_full_gradients(full_grads: list[list[dict]]) -> list[dict]:
    averaged = []
    for idx, first in enumerate(full_grads[0]):
        tensors = [group_grad[idx]["W"].float() for group_grad in full_grads]
        avg = torch.stack(tensors).mean(dim=0).to(first["W"].dtype)
        averaged.append(
            {
                "kind": first["kind"],
                "W": avg,
                "axis": first.get("axis"),
                "unit": first.get("unit", 1),
            }
        )
    return averaged


def _install_local_grads(model: nn.Module, staged: list[dict], group: DpTpGroup, rank: int) -> None:
    tp_rank = group.ranks.index(rank)
    for param, entry in zip(model.parameters(), staged):
        grad = _slice_full(
            entry["W"],
            axis=entry.get("axis"),
            tp_size=group.tp_size,
            tp_rank=tp_rank,
        )
        param.grad = grad.to(param.device, dtype=param.dtype).clone()


def _sync_heterogeneous_gradients(
    *,
    model: nn.Module,
    layout: DpTpLayout,
    group: DpTpGroup,
    rank: int,
    survivor_pg,
) -> None:
    entries_by_rank = _collect_snapshots(_local_grad_snapshot(model, rank), survivor_pg)
    full_grads = [_assemble_full(entries_by_rank, live_group) for live_group in layout.groups if live_group.tp_size > 0]
    averaged = _average_full_gradients(full_grads)
    _install_local_grads(model, averaged, group, rank)


def _emit_transition(control: ControlClient, *, rank: int, failed_rank: int, layout: DpTpLayout) -> None:
    control.event(
        "transition_applied",
        rank=rank,
        framework="fluidft_dptp",
        transition="dptp_heterogeneous_reshard",
        failed_rank=failed_rank,
        layout=layout.to_metadata(),
    )


def _propose_transition(
    control: ControlClient,
    *,
    rank: int,
    event: dict,
    failed_rank: int,
    layout: DpTpLayout,
) -> None:
    survivor_ranks = tuple(layout.survivor_ranks)
    if not survivor_ranks or rank != min(survivor_ranks):
        return
    control.recovery_proposal(
        RecoveryProposal(
            failed_rank=failed_rank,
            failure_id=event.get("failure_id"),
            transition="dptp_heterogeneous_reshard",
            pre_membership_epoch=int(event.get("pre_membership_epoch", 0)),
            survivor_ranks=survivor_ranks,
            proposer_rank=rank,
            plan={
                "transition": "dptp_heterogeneous_reshard",
                "layout": layout.to_metadata(),
            },
            runtime_steps=(
                "quiesce",
                "rebuild_survivor_group",
                "redistribute_dp_tp_state",
                "resume",
            ),
        ),
        rank=rank,
    )


def _planned_fault_ranks() -> list[int]:
    plan = os.environ.get("FAULT_PLAN", "")
    out = []
    for item in plan.split("+"):
        item = item.strip()
        if not item:
            continue
        rank_s = item.split("@", 1)[0]
        try:
            out.append(int(rank_s))
        except ValueError:
            continue
    return out


def _planned_layouts(initial: DpTpLayout) -> list[DpTpLayout]:
    layouts = [initial]
    current = initial
    for failed_rank in _planned_fault_ranks():
        current = current.drop_rank(failed_rank)
        layouts.append(current)
    return layouts


def _precreate_groups(layouts: list[DpTpLayout], rank: int):
    tp_groups = {}
    survivor_groups = {}
    survivor_keys = sorted({layout.survivor_ranks for layout in layouts})
    tp_keys = sorted({group.ranks for layout in layouts for group in layout.groups})

    # All ranks create every planned group in the same order. This is slower at
    # startup, but avoids deadlocks with overlapping process groups.
    for key in survivor_keys:
        pg = _new_survivor_group(key)
        if rank in set(key):
            survivor_groups[key] = pg
    for key in tp_keys:
        pg = _new_tp_group(key)
        if rank in set(key):
            tp_groups[key] = pg
    return tp_groups, survivor_groups


def main() -> None:
    args = parse_args()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world != args.dp * args.tp:
        raise SystemExit(f"WORLD_SIZE={world} must equal dp*tp={args.dp * args.tp}")

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("gloo")
    layout = DpTpLayout.rectangular(dp=args.dp, tp=args.tp)
    tp_group_cache, survivor_group_cache = _precreate_groups(_planned_layouts(layout), rank)
    group = layout.group_for_rank(rank)
    if group is None:
        raise SystemExit(f"rank {rank} is not in initial layout {layout}")
    tp_group = tp_group_cache[group.ranks]
    survivor_pg = survivor_group_cache[layout.survivor_ranks]
    dp_rank = group.dp_rank
    tp_rank = group.ranks.index(rank)

    control = ControlClient(args.control_url, run_id=args.run_id)
    ready = control.event(
        "trainer_ready",
        rank=rank,
        framework="fluidft_dptp",
        world=world,
        dp=args.dp,
        tp=args.tp,
        dp_rank=dp_rank,
        tp_rank=tp_rank,
    )
    last_control_seq = int((ready or {}).get("seq", 0))

    model, opt = _build_model(
        hidden=args.hidden,
        group=group,
        rank=rank,
        tp_group=tp_group,
        device=device,
        staged=_full_initial_state(args.hidden, device),
        lr=args.lr,
    )
    applied_faults: set[int] = set()
    ready_hold_s = float(os.environ.get("FLUIDFT_READY_HOLD_SECONDS", "0.0"))

    def poll_recovery_event() -> tuple[int, dict | None]:
        nonlocal last_control_seq
        latest = last_control_seq
        selected = None
        for event in control.events_after(last_control_seq):
            latest = max(latest, int(event["seq"]))
            if event.get("kind") not in {"recovery_requested", "transition_committed"}:
                continue
            failed = int(event.get("failed_rank", event.get("rank")))
            if failed not in applied_faults:
                selected = event
                break
        last_control_seq = latest
        return latest, selected

    def wait_for_commit(failed_rank: int) -> dict:
        nonlocal last_control_seq
        deadline = time.time() + float(os.environ.get("FLUIDFT_TRANSITION_COMMIT_TIMEOUT", "300"))
        while time.time() <= deadline:
            for event in control.events_after(last_control_seq):
                last_control_seq = max(last_control_seq, int(event["seq"]))
                if event.get("kind") != "transition_committed":
                    continue
                if int(event.get("failed_rank", event.get("rank"))) == failed_rank:
                    return event
            time.sleep(0.05)
        raise TimeoutError(f"transition commit for rank {failed_rank} timed out")

    def recover_from_fault(event: dict, step: int) -> bool:
        nonlocal layout, group, tp_group, survivor_pg, model, opt, dp_rank, tp_rank
        failed_rank = int(event.get("failed_rank", event.get("rank")))
        if failed_rank in applied_faults:
            return True
        next_layout = layout.drop_rank(failed_rank)
        if event.get("kind") == "recovery_requested":
            _propose_transition(
                control,
                rank=rank,
                event=event,
                failed_rank=failed_rank,
                layout=next_layout,
            )
            event = wait_for_commit(failed_rank)
        if event.get("kind") != "transition_committed":
            return True
        applied_faults.add(failed_rank)
        if rank == failed_rank or rank not in set(next_layout.survivor_ranks):
            control.event(
                "rank_parked",
                rank=rank,
                framework="fluidft_dptp",
                failed_rank=failed_rank,
                step=step,
            )
            return False

        control.boundary_phase(
            rank=rank,
            framework="fluidft_dptp",
            phase=BoundaryPhase.RECOVERING,
            boundary_id=f"step-{step}",
            step=step,
        )
        next_survivor_pg = survivor_group_cache[next_layout.survivor_ranks]
        entries_by_rank = _collect_snapshots(_local_state_snapshot(model, opt, rank), next_survivor_pg)
        staged = _assemble_full(entries_by_rank, _donor_group(layout))
        layout = next_layout
        group = layout.group_for_rank(rank)
        if group is None:
            return False
        tp_group = tp_group_cache[group.ranks]
        survivor_pg = next_survivor_pg
        model, opt = _build_model(
            hidden=args.hidden,
            group=group,
            rank=rank,
            tp_group=tp_group,
            device=device,
            staged=staged,
            lr=args.lr,
        )
        dp_rank = group.dp_rank
        tp_rank = group.ranks.index(rank)
        _emit_transition(control, rank=rank, failed_rank=failed_rank, layout=layout)
        return True

    start = time.time()
    for step in range(args.steps):
        boundary_id = f"step-{step}"
        dist.barrier(group=survivor_pg)
        control.boundary_phase(
            rank=rank,
            framework="fluidft_dptp",
            phase=BoundaryPhase.READY,
            boundary_id=boundary_id,
            step=step,
        )
        if ready_hold_s > 0:
            deadline = time.time() + ready_hold_s
            while time.time() < deadline:
                _, event = poll_recovery_event()
                if event is not None:
                    if not recover_from_fault(event, step):
                        dist.destroy_process_group()
                        return
                    break
                time.sleep(min(0.05, max(0.0, deadline - time.time())))
        _, event = poll_recovery_event()
        if event is not None and not recover_from_fault(event, step):
            dist.destroy_process_group()
            return

        gen = torch.Generator(device=device).manual_seed(9000 + step * args.dp + dp_rank)
        x = torch.randn(args.batch, args.hidden, generator=gen, device=device)
        target = torch.sin(x)
        opt.zero_grad(set_to_none=True)
        control.boundary_phase(
            rank=rank,
            framework="fluidft_dptp",
            phase=BoundaryPhase.FORWARD,
            boundary_id=boundary_id,
            step=step,
        )
        loss = torch.nn.functional.mse_loss(model(x), target)
        control.boundary_phase(
            rank=rank,
            framework="fluidft_dptp",
            phase=BoundaryPhase.BACKWARD,
            boundary_id=boundary_id,
            step=step,
        )
        loss.backward()
        _sync_heterogeneous_gradients(
            model=model,
            layout=layout,
            group=group,
            rank=rank,
            survivor_pg=survivor_pg,
        )
        control.boundary_phase(
            rank=rank,
            framework="fluidft_dptp",
            phase=BoundaryPhase.OPTIMIZER_STEP,
            boundary_id=boundary_id,
            step=step,
        )
        opt.step()
        torch.cuda.synchronize(device)
        control.boundary_phase(
            rank=rank,
            framework="fluidft_dptp",
            phase=BoundaryPhase.COMMITTED,
            boundary_id=boundary_id,
            step=step,
        )
        if rank == 0:
            row = {
                "event": "metric_step",
                "framework": "fluidft_dptp",
                "rank": rank,
                "step": step,
                "loss": float(loss.detach().cpu()),
                "elapsed_s": time.time() - start,
                "dp": args.dp,
                "tp": args.tp,
                "tp_sizes": list(layout.tp_sizes),
                "hidden": args.hidden,
            }
            print(json.dumps(row, sort_keys=True), flush=True)
            _write_jsonl(args.jsonl, row)
            control.event("metric_step", **row)

    if rank == 0:
        row = {
            "event": "complete",
            "framework": "fluidft_dptp",
            "rank": rank,
            "steps": args.steps,
            "elapsed_s": time.time() - start,
            "dp": args.dp,
            "tp": args.tp,
        }
        _write_jsonl(args.jsonl, row)
        control.event("trainer_complete", **row)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
