"""Example: dynamic Grow via the SparePoolLauncher (DP=4 -> 3 -> 4).

End-to-end demonstration of the elastic launcher path:

    Phase 1 (steps 0..14):  active = {0, 1, 2, 3}              (DP=4)
    Phase 2 (step 15):      drop rank 1 -> active = {0, 2, 3}  (DP=3)
    Phase 3 (steps 16..29): train on DP=3 for 14 more steps
    Phase 4 (step 30):      activate spare rank 4 -> active = {0, 2, 3, 4}  (DP=4)
    Phase 5 (steps 31..45): train on the new DP=4

This exercises:
  - `fluidft.SparePoolLauncher`: spawns 5 physical workers (4 active +
    1 spare), each with a fluidft.RoleArbiter managing the active subgroup.
  - `DropUnit`: rank 1 leaves the active subgroup via dist.new_group on
    the survivors. The spare rank 4 stays parked.
  - `Grow`: the Join event activates rank 4, which receives the model
    state via a BroadcastState op (no DTensor cross-mesh needed for a
    Replicated axis -- BroadcastState carries the full parameter set
    from an existing active rank).
  - Loss continuity across both transitions.
  - Wall-clock recovery time for both DropUnit and Grow.

Run: `python examples/dp_grow.py`
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.nn as nn

import fluidft as flft
from fluidft.compute.axes import Replicated
from fluidft.observe.events import Join, Loss
from fluidft.backend.torch.launcher import (
    DropRequest,
    JoinRequest,
    SparePoolLauncher,
    StopRequest,
)

log = logging.getLogger("dp_grow")

# Hyperparameters.
N_MAX = 5             # 4 initial + 1 spare
N_INITIAL_ACTIVE = 4
N_PRE_DROP = 60       # train at least this many steps before drop
N_BETWEEN = 60        # train at least this many steps between drop and join
N_POST_JOIN = 60      # train at least this many steps after join
DROP_RANK = 1         # active rank to drop
JOIN_TARGET = 4       # spare rank to activate
HIDDEN = 512
LR = 1e-3
SEED = 1234


class TinyMLP(nn.Module):
    def __init__(self, hidden: int = HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),
        )

    def forward(self, x):
        return self.net(x)


def _make_batch(rank, batch=64, device="cuda"):
    g = torch.Generator(device=device).manual_seed(SEED + rank)
    x = torch.randn(batch, HIDDEN, generator=g, device=device)
    g2 = torch.Generator(device=device).manual_seed(SEED + 9999)
    y = torch.randn(batch, HIDDEN, generator=g2, device=device)
    return x, y


def _allreduce_grads(model, group, world):
    for p in model.parameters():
        if p.grad is None:
            continue
        dist.all_reduce(p.grad.data, op=dist.ReduceOp.SUM, group=group)
        p.grad.data.div_(world)


def _broadcast_full_state(model, opt, *, group, src_rank: int) -> None:
    """Replicated Grow runtime: broadcast every parameter and AdamW state
    tensor from `src_rank` over `group` (which must include both src_rank
    and the new rank).

    On the new rank, this populates the model with the source's weights and
    the optimizer with the source's `m`, `v`, `step`. On the source it is
    a no-op for correctness (it just sends the data).
    """
    for p in model.parameters():
        dist.broadcast(p.data, src=src_rank, group=group)
    # AdamW state: every active rank already has m, v, step from the
    # previous training; the spare doesn't have any optimizer state yet.
    # The opt.step() call in the previous loop iteration created m, v
    # for every parameter on the active ranks. The spare's optimizer was
    # built with the same parameters but no state has been initialized
    # yet (lazy: it appears on first opt.step).
    # Force-initialize the spare's state to match the source by sending
    # m, v, step.
    for opt_group in opt.param_groups:
        for p in opt_group["params"]:
            st = opt.state[p]
            if "exp_avg" not in st:
                st["exp_avg"] = torch.zeros_like(p)
                st["exp_avg_sq"] = torch.zeros_like(p)
            dist.broadcast(st["exp_avg"], src=src_rank, group=group)
            dist.broadcast(st["exp_avg_sq"], src=src_rank, group=group)
            # AdamW's `step` is a CPU tensor by default, but NCCL only
            # supports GPU tensors. Move it on-device for the broadcast.
            if "step" in st:
                step_gpu = st["step"].to(p.device, dtype=torch.float32)
            else:
                step_gpu = torch.zeros((), dtype=torch.float32, device=p.device)
            dist.broadcast(step_gpu, src=src_rank, group=group)
            st["step"] = step_gpu


def worker(ctx) -> None:
    rank = ctx.rank
    try:
        os.environ.setdefault("NCCL_NET_PLUGIN", "none")
        os.environ.setdefault("NCCL_DEBUG", "WARN")
        os.environ.setdefault("TORCH_NCCL_ENABLE_MONITORING", "0")
        torch.cuda.set_device(rank)
        dist.init_process_group(
            backend="nccl",
            device_id=torch.device(f"cuda:{rank}"),
        )
        arbiter = ctx.activate_arbiter(backend="nccl")

        torch.manual_seed(SEED)
        device = f"cuda:{rank}"
        model = TinyMLP().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR)
        loss_fn = nn.MSELoss()

        # If we are NOT in the initial active set, freeze our weights at
        # zero so we don't drift while we wait. (The activation broadcast
        # will overwrite anyway.) This keeps the model on the GPU; it does
        # NOT consume any extra memory beyond what was already allocated.
        if not arbiter.am_active:
            for p in model.parameters():
                p.data.zero_()

        losses_phase = [[], [], []]   # before drop / between / after grow
        recoveries: dict[str, float] = {}
        phase = 0  # 0 = pre-drop, 1 = post-drop, 2 = post-grow
        # Each rank caps its per-phase step count to keep the run bounded.
        # The actual phase boundaries are driven by the supervisor's
        # control messages; once a rank reaches the cap it idles and
        # continues to participate in arbiter collectives.
        budgets = [N_PRE_DROP, N_BETWEEN, N_POST_JOIN]
        stopping = False

        while not stopping:
            # Drain control messages first; they must be processed by ALL
            # N_MAX ranks in lockstep (collective new_group inside).
            msg = ctx.poll_control(timeout=0.0)
            if msg is not None:
                if isinstance(msg, JoinRequest):
                    t0 = time.perf_counter()
                    spares = sorted(
                        set(range(arbiter.n_max)) - set(arbiter.active_ranks)
                    )
                    target = msg.target_rank or (spares[0] if spares else None)
                    pre_w_sum = float(
                        next(model.parameters()).data.sum().item()
                    )
                    bridge_pg, _ = arbiter.build_bridge_pg(target)
                    src_rank = arbiter.active_ranks[0]
                    if rank in arbiter.active_ranks or rank == target:
                        _broadcast_full_state(
                            model, opt, group=bridge_pg, src_rank=src_rank,
                        )
                    arbiter.process_control(msg)
                    post_w_sum = float(
                        next(model.parameters()).data.sum().item()
                    )
                    recoveries["grow"] = time.perf_counter() - t0
                    recoveries["_grow_pre_w"] = pre_w_sum
                    recoveries["_grow_post_w"] = post_w_sum
                    phase = 2
                elif isinstance(msg, DropRequest):
                    t0 = time.perf_counter()
                    arbiter.process_control(msg)
                    recoveries["drop"] = time.perf_counter() - t0
                    phase = 1
                elif isinstance(msg, StopRequest):
                    arbiter.process_control(msg)
                    stopping = True
                    break
                continue

            if not arbiter.am_active:
                time.sleep(0.005)
                continue
            if len(losses_phase[phase]) >= budgets[phase]:
                time.sleep(0.005)
                continue

            x, y = _make_batch(rank, device=device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            _allreduce_grads(model, arbiter.active_pg, len(arbiter.active_ranks))
            opt.step()

            v = float(loss.detach().cpu().item())
            losses_phase[phase].append(v)

        ctx.report({
            "ok": True,
            "losses_phase": losses_phase,
            "recoveries": recoveries,
            "final_active_ranks": arbiter.active_ranks,
            "am_active": arbiter.am_active,
        })

    except Exception as exc:
        import traceback
        ctx.report({
            "ok": False,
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
    if torch.cuda.device_count() < N_MAX:
        print(f"need {N_MAX} GPUs, have {torch.cuda.device_count()}")
        sys.exit(1)

    sup = SparePoolLauncher(
        worker_fn=worker,
        n_max=N_MAX,
        n_initial_active=N_INITIAL_ACTIVE,
        backend="nccl",
    )
    sup.start()
    # Allow generous time for NCCL init + arbiter setup before sending the
    # first control message (NCCL handshake on T4 takes ~3-5s).
    time.sleep(8.0)
    print(f"phase 0 has been running; requesting DropUnit(rank={DROP_RANK})")
    sup.request_drop(target_rank=DROP_RANK)
    time.sleep(6.0)
    print(f"phase 1 has been running; requesting Grow(rank={JOIN_TARGET})")
    sup.request_join(target_rank=JOIN_TARGET)
    time.sleep(6.0)
    print("phase 2 has been running; stopping")
    sup.request_stop()
    results = sup.wait(timeout=60)
    results = [r for r in results if "ok" in r]

    print("\n========== fluidft elastic Grow demo: DP=4 -> 3 -> 4 ==========")
    by_rank = {r["rank"]: r for r in results}
    for rank in sorted(by_rank):
        r = by_rank[rank]
        if not r.get("ok", False):
            print(f"rank {rank}: ERROR -- {r.get('error', 'unknown')}")
            print(r.get("tb", ""))
            sys.exit(1)
        recs = {
            k: f"{v*1000:.1f}ms" for k, v in r["recoveries"].items()
            if not k.startswith("_")
        }
        active = "active" if r["am_active"] else "spare"
        ph = r["losses_phase"]
        loss_summary = []
        for i, label in enumerate(("pre-drop", "post-drop", "post-grow")):
            if ph[i]:
                loss_summary.append(f"{label}=[{ph[i][0]:.4f} -> {ph[i][-1]:.4f}, n={len(ph[i])}]")
            else:
                loss_summary.append(f"{label}=(none)")
        print(
            f"rank {rank} ({active}): {' | '.join(loss_summary)}, "
            f"recoveries={recs}, final_active={r['final_active_ranks']}"
        )

    survivors = [r for r in results if r["am_active"]]
    print(f"\n{len(survivors)} ranks active at end (expected 4 = "
          f"original 4 - drop 1 + spare 1)")
    assert len(survivors) == 4, survivors

    # Verify loss continuity for ranks that were active throughout phases 0+1.
    for r in results:
        if r["losses_phase"][0] and r["losses_phase"][1]:
            last_pre = r["losses_phase"][0][-1]
            first_post = r["losses_phase"][1][0]
            assert first_post < last_pre * 5.0 + 1.0, (
                f"rank {r['rank']}: drop loss spike {last_pre:.4f} -> {first_post:.4f}"
            )

    # Verify the broadcast actually mutated the spare's weights -- not by
    # comparing losses (the active ranks overfit to a per-rank fixed batch
    # so their losses are ~0, while the spare sees a *novel* batch the
    # model never trained on, so it pays a one-step adaptation cost) but
    # by checking the weight-sum bookkeeping recorded inline above.
    spare = by_rank[JOIN_TARGET]
    actives = [by_rank[r] for r in (0, 2, 3)]
    spare_pre = spare["recoveries"].get("_grow_pre_w")
    spare_post = spare["recoveries"].get("_grow_post_w")
    active_post = [a["recoveries"]["_grow_post_w"] for a in actives
                   if "_grow_post_w" in a["recoveries"]]
    print(f"\nbroadcast sanity: spare's weight-sum {spare_pre:.1f} -> "
          f"{spare_post:.1f}; active ranks' weight-sums = {active_post}")
    assert abs(spare_pre) < 1e-3, (
        f"spare started with non-zero weights ({spare_pre}); test setup bug"
    )
    assert abs(spare_post - active_post[0]) < 1e-2, (
        f"spare's weights ({spare_post}) do not match active rank's "
        f"({active_post[0]}) after broadcast: bridge-PG broadcast failed"
    )

    # Verify the spare converges to a low loss after a few adaptation
    # steps -- this is the meaningful end-to-end signal.
    spare_phase2 = spare["losses_phase"][2]
    if spare_phase2:
        first, last = spare_phase2[0], spare_phase2[-1]
        print(f"spare adapts: phase-2 loss {first:.4f} -> {last:.4f}")
        assert last < first, (
            f"spare's loss did not decrease ({first} -> {last}): training broken"
        )
        assert last < 0.01, (
            f"spare's final loss {last} is too high; broadcast may not have "
            "transferred trained weights"
        )

    # Recovery wall-clock summary.
    drop_recs = [r["recoveries"]["drop"] for r in results
                 if "drop" in r["recoveries"]]
    grow_recs = [r["recoveries"]["grow"] for r in results
                 if "grow" in r["recoveries"]]
    if drop_recs:
        print(f"\nDropUnit recovery (median across all ranks): "
              f"{sorted(drop_recs)[len(drop_recs)//2]*1000:.1f} ms")
    if grow_recs:
        print(f"Grow recovery (median across all ranks): "
              f"{sorted(grow_recs)[len(grow_recs)//2]*1000:.1f} ms")
    print("\nAll assertions passed.")


if __name__ == "__main__":
    main()
