"""Example: live GPU replacement on a 2DP x 3TP mesh (6 active + 1 spare).

This is the runtime analogue of ``fluidft.Swap`` on a 2D mesh:

  - Initial logical mesh (row-major):
        dp=0: [0, 1, 2]
        dp=1: [3, 4, 5]
        spare: [6]

  - Fault:
        physical rank 4 (logical slot dp=1,tp=1) is declared failed.

  - Replacement:
        spare rank 6 is promoted into the failed logical slot, yielding
        the post-fault mesh

        dp=0: [0, 1, 2]
        dp=1: [3, 6, 5]

Because the model is replicated across DP and sharded across TP, the
replacement rank only needs the *local TP shard* that was previously on
rank 4. That shard already exists, bit-for-bit, on rank 1 (same TP
position, other DP row), so the live recovery is:

  1. Quiesce after a training step.
  2. Broadcast local parameter shards + AdamW state from rank 1 to rank 6.
  3. Rebuild the DP/TP process groups around the new slot map.
  4. Continue training without restarting processes or loading a checkpoint.

Run:

    python examples/swap_2d_runtime.py
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
import socket
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F


log = logging.getLogger("swap_2d_runtime")

WORLD_SIZE = 7          # 6 active ranks + 1 spare
DP = 2
TP = 3
ACTIVE_SLOTS = DP * TP

FAILED_RANK = 4
SPARE_RANK = 6
FAILED_SLOT = 4         # logical (dp=1, tp=1)
SOURCE_SLOT = 1         # logical (dp=0, tp=1) -- same TP shard, other DP row

HIDDEN = 384
FFN = 1152
BATCH = 32
PRE_STEPS = 24
POST_STEPS = 24
LR = 1e-3
SEED = 1234


class ColumnParallelLinear:
    """Linear with weights sharded over TP on the output dimension."""

    def __init__(self, in_features, out_features, tp_size, tp_rank, device, gen):
        assert out_features % tp_size == 0
        shard = out_features // tp_size
        std = (2.0 / in_features) ** 0.5
        self.W_local = torch.empty(
            shard, in_features, device=device
        ).normal_(0.0, std, generator=gen)
        self.W_local.requires_grad_(True)

    def forward(self, x):
        return x @ self.W_local.t()

    def parameters(self):
        return [self.W_local]


class RowParallelLinear:
    """Linear with weights sharded over TP on the input dimension."""

    def __init__(self, in_features, out_features, tp_size, tp_rank, device, gen, tp_pg):
        assert in_features % tp_size == 0
        shard = in_features // tp_size
        std = (2.0 / in_features) ** 0.5
        self.W_local = torch.empty(
            out_features, shard, device=device
        ).normal_(0.0, std, generator=gen)
        self.W_local.requires_grad_(True)
        self.tp_pg = tp_pg

    def forward(self, x):
        partial = x @ self.W_local.t()
        if self.tp_pg is None:
            raise RuntimeError("RowParallelLinear.tp_pg is unset on an active rank")
        return _AllReduce.apply(partial, self.tp_pg)

    def parameters(self):
        return [self.W_local]


class ParallelMLP:
    """A tiny TP-sharded MLP replicated across DP."""

    def __init__(self, hidden, ffn, tp_size, tp_rank, device, tp_pg, seed_offset=0):
        gen = torch.Generator(device=device).manual_seed(SEED + seed_offset + tp_rank)
        self.fc1 = ColumnParallelLinear(hidden, ffn, tp_size, tp_rank, device, gen)
        self.fc2 = RowParallelLinear(ffn, hidden, tp_size, tp_rank, device, gen, tp_pg)

    def set_tp_pg(self, tp_pg):
        self.fc2.tp_pg = tp_pg

    def parameters(self):
        return self.fc1.parameters() + self.fc2.parameters()

    def forward(self, x):
        return self.fc2.forward(F.gelu(self.fc1.forward(x)))


class _AllReduce(torch.autograd.Function):
    """Forward all-reduce with identity backward for row-parallel layers."""

    @staticmethod
    def forward(ctx, x, pg):
        ctx.pg = pg
        x = x.contiguous()
        dist.all_reduce(x, group=pg)
        return x

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out, None


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _slot_to_coord(slot: int) -> tuple[int, int]:
    return divmod(slot, TP)


def _coord_to_slot(dp_idx: int, tp_idx: int) -> int:
    return dp_idx * TP + tp_idx


def _logical_coord(slot_owner: list[int], rank: int) -> tuple[int, int] | None:
    if rank not in slot_owner:
        return None
    return _slot_to_coord(slot_owner.index(rank))


def _active_ranks(slot_owner: list[int]) -> list[int]:
    return list(slot_owner)


def _build_mesh_groups(slot_owner: list[int], rank: int):
    """Rebuild TP-row and DP-column groups for the current slot map."""
    tp_pg = None
    dp_pg = None
    coord = _logical_coord(slot_owner, rank)

    tp_rows = [
        [slot_owner[_coord_to_slot(dp_idx, tp_idx)] for tp_idx in range(TP)]
        for dp_idx in range(DP)
    ]
    dp_cols = [
        [slot_owner[_coord_to_slot(dp_idx, tp_idx)] for dp_idx in range(DP)]
        for tp_idx in range(TP)
    ]

    for dp_idx, row in enumerate(tp_rows):
        g = dist.new_group(ranks=row, backend="nccl")
        if coord is not None and coord[0] == dp_idx:
            tp_pg = g

    for tp_idx, col in enumerate(dp_cols):
        g = dist.new_group(ranks=col, backend="nccl")
        if coord is not None and coord[1] == tp_idx:
            dp_pg = g

    return tp_pg, dp_pg, coord, _active_ranks(slot_owner)


def _make_batch(logical_dp: int, step: int, device: str):
    """Deterministic per-DP-row batches shared by all TP ranks in the row."""
    g = torch.Generator(device="cpu").manual_seed(SEED + logical_dp * 1000 + step)
    x = torch.randn(BATCH, HIDDEN, generator=g)
    y = torch.randn(BATCH, HIDDEN, generator=g)
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def _avg_grads_dp(params, dp_pg):
    n = dist.get_world_size(dp_pg)
    for p in params:
        if p.grad is None:
            continue
        dist.all_reduce(p.grad.data, group=dp_pg)
        p.grad.data.div_(n)


def _ensure_adam_state(opt, p):
    st = opt.state[p]
    if "exp_avg" not in st:
        st["exp_avg"] = torch.zeros_like(p)
    if "exp_avg_sq" not in st:
        st["exp_avg_sq"] = torch.zeros_like(p)
    if "step" not in st:
        st["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
    elif not torch.is_tensor(st["step"]):
        st["step"] = torch.tensor(float(st["step"]), dtype=torch.float32, device=p.device)
    else:
        st["step"] = st["step"].to(p.device, dtype=torch.float32)
    return st


def _broadcast_local_state(model, opt, *, group, src_rank: int) -> None:
    """Broadcast one TP-local shard set + AdamW state from src_rank."""
    for p in model.parameters():
        dist.broadcast(p.data, src=src_rank, group=group)
    for p in model.parameters():
        st = _ensure_adam_state(opt, p)
        dist.broadcast(st["exp_avg"], src=src_rank, group=group)
        dist.broadcast(st["exp_avg_sq"], src=src_rank, group=group)
        dist.broadcast(st["step"], src=src_rank, group=group)


def _first_param_sum(model) -> float:
    return float(model.parameters()[0].detach().sum().item())


def _first_exp_avg_sum(opt, model) -> float:
    p = model.parameters()[0]
    st = _ensure_adam_state(opt, p)
    return float(st["exp_avg"].detach().sum().item())


def _initial_slot_owner() -> list[int]:
    return [0, 1, 2, 3, 4, 5]


def worker(rank: int, world: int, port: int, results_q) -> None:
    try:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ["MASTER_PORT"] = str(port)
        os.environ.setdefault("NCCL_NET_PLUGIN", "none")
        os.environ.setdefault("NCCL_DEBUG", "WARN")
        os.environ.setdefault("TORCH_NCCL_ENABLE_MONITORING", "0")

        torch.cuda.set_device(rank)
        dist.init_process_group(
            backend="nccl",
            rank=rank,
            world_size=world,
            device_id=torch.device(f"cuda:{rank}"),
        )
        device = f"cuda:{rank}"

        home_slot = rank if rank < ACTIVE_SLOTS else FAILED_SLOT
        _, home_tp = _slot_to_coord(home_slot)
        model = ParallelMLP(
            hidden=HIDDEN,
            ffn=FFN,
            tp_size=TP,
            tp_rank=home_tp,
            device=device,
            tp_pg=None,
            seed_offset=17,
        )
        opt = torch.optim.AdamW(model.parameters(), lr=LR)

        if rank == SPARE_RANK:
            for p in model.parameters():
                p.data.zero_()

        slot_owner = _initial_slot_owner()
        tp_pg, dp_pg, coord, active_ranks = _build_mesh_groups(slot_owner, rank)
        model.set_tp_pg(tp_pg)

        pre_losses = []
        post_losses = []
        recoveries = {}

        for step in range(PRE_STEPS + POST_STEPS):
            if step == PRE_STEPS:
                dist.barrier()
                t0 = time.perf_counter()
                bridge = dist.new_group(ranks=[SOURCE_SLOT, SPARE_RANK], backend="nccl")
                if rank in (SOURCE_SLOT, SPARE_RANK):
                    recoveries["_swap_pre_w"] = _first_param_sum(model)
                    recoveries["_swap_pre_m"] = _first_exp_avg_sum(opt, model)
                    _broadcast_local_state(model, opt, group=bridge, src_rank=SOURCE_SLOT)
                    recoveries["_swap_post_w"] = _first_param_sum(model)
                    recoveries["_swap_post_m"] = _first_exp_avg_sum(opt, model)

                dist.barrier()
                slot_owner = list(slot_owner)
                slot_owner[FAILED_SLOT] = SPARE_RANK
                tp_pg, dp_pg, coord, active_ranks = _build_mesh_groups(slot_owner, rank)
                model.set_tp_pg(tp_pg)
                recoveries["swap"] = time.perf_counter() - t0
                dist.barrier()

            if coord is not None and rank in active_ranks:
                logical_dp, logical_tp = coord
                assert logical_tp == home_tp, (
                    f"rank {rank}: logical tp={logical_tp}, expected shard tp={home_tp}"
                )
                x, y = _make_batch(logical_dp, step, device)
                opt.zero_grad(set_to_none=True)
                out = model.forward(x)
                loss = F.mse_loss(out, y)
                loss.backward()
                _avg_grads_dp(model.parameters(), dp_pg)
                opt.step()
                v = float(loss.detach().cpu().item())
                if step < PRE_STEPS:
                    pre_losses.append(v)
                else:
                    post_losses.append(v)

            dist.barrier()

        results_q.put({
            "ok": True,
            "rank": rank,
            "pre_losses": pre_losses,
            "post_losses": post_losses,
            "recoveries": recoveries,
            "am_active": rank in active_ranks,
            "coord": coord,
            "final_active_ranks": active_ranks,
        })
    except Exception as exc:
        import traceback

        results_q.put({
            "ok": False,
            "rank": rank,
            "error": f"{type(exc).__name__}: {exc}",
            "tb": traceback.format_exc(),
        })
    finally:
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="[%(name)s] %(message)s",
    )

    if torch.cuda.device_count() < WORLD_SIZE:
        print(f"need {WORLD_SIZE} GPUs, have {torch.cuda.device_count()}")
        sys.exit(1)

    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=worker, args=(rank, WORLD_SIZE, port, q))
        for rank in range(WORLD_SIZE)
    ]
    for p in procs:
        p.start()

    results = []
    for _ in range(WORLD_SIZE):
        results.append(q.get(timeout=180))

    for p in procs:
        p.join(timeout=10)

    failures = [r for r in results if not r.get("ok", False)]
    if failures:
        for f in failures:
            print(f"rank {f['rank']}: ERROR -- {f['error']}")
            print(f["tb"])
        sys.exit(1)

    by_rank = {r["rank"]: r for r in results}

    print("\n========== fluidft 2DPx3TP Swap demo ==========")
    print(f"initial active ranks: {_initial_slot_owner()}")
    print(
        f"fault: rank {FAILED_RANK} at logical slot {FAILED_SLOT}; "
        f"replacement: spare rank {SPARE_RANK}; source peer: rank {SOURCE_SLOT}"
    )

    for rank in sorted(by_rank):
        r = by_rank[rank]
        active = "active" if r["am_active"] else "inactive"
        recs = {
            k: f"{v * 1000:.1f}ms" for k, v in r["recoveries"].items()
            if not k.startswith("_")
        }
        pre = r["pre_losses"]
        post = r["post_losses"]
        summary = []
        if pre:
            summary.append(f"pre=[{pre[0]:.4f}->{pre[-1]:.4f}, n={len(pre)}]")
        else:
            summary.append("pre=(none)")
        if post:
            summary.append(f"post=[{post[0]:.4f}->{post[-1]:.4f}, n={len(post)}]")
        else:
            summary.append("post=(none)")
        print(
            f"rank {rank} ({active}, coord={r['coord']}): {' | '.join(summary)}, "
            f"recoveries={recs}, final_active={r['final_active_ranks']}"
        )

    final_active = [r["rank"] for r in results if r["am_active"]]
    print(f"\nfinal active ranks: {sorted(final_active)}")
    assert sorted(final_active) == [0, 1, 2, 3, 5, 6], final_active

    # The spare must have received the source TP shard and Adam state.
    src = by_rank[SOURCE_SLOT]["recoveries"]
    spare = by_rank[SPARE_RANK]["recoveries"]
    print(
        "broadcast sanity: "
        f"spare weight sum {spare['_swap_pre_w']:.3f} -> {spare['_swap_post_w']:.3f}, "
        f"source post weight sum {src['_swap_post_w']:.3f}; "
        f"spare m-sum {spare['_swap_pre_m']:.3f} -> {spare['_swap_post_m']:.3f}, "
        f"source post m-sum {src['_swap_post_m']:.3f}"
    )
    assert abs(spare["_swap_pre_w"]) < 1e-3, spare["_swap_pre_w"]
    assert abs(spare["_swap_post_w"] - src["_swap_post_w"]) < 1e-3
    assert abs(spare["_swap_post_m"] - src["_swap_post_m"]) < 1e-3

    # Loss continuity for the ranks that were active both before and after.
    for rank in (0, 1, 2, 3, 5):
        pre_last = by_rank[rank]["pre_losses"][-1]
        post_first = by_rank[rank]["post_losses"][0]
        assert post_first < pre_last * 5.0 + 1.0, (
            f"rank {rank}: swap loss spike {pre_last:.4f} -> {post_first:.4f}"
        )

    # The promoted spare should quickly settle rather than exploding.
    spare_post = by_rank[SPARE_RANK]["post_losses"]
    if spare_post:
        print(f"replacement spare adapts: {spare_post[0]:.4f} -> {spare_post[-1]:.4f}")
        assert spare_post[-1] < spare_post[0] * 1.2 + 0.5

    swap_recs = [
        r["recoveries"]["swap"] for r in results if "swap" in r["recoveries"]
    ]
    if swap_recs:
        swap_ms = sorted(swap_recs)[len(swap_recs) // 2] * 1000.0
        print(f"\nSwap recovery (median across all ranks): {swap_ms:.1f} ms")

    print("\nAll assertions passed.")


if __name__ == "__main__":
    main()
