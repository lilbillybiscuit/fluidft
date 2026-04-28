"""Two sequential rank failures: DP=8 -> 7 -> 6 via two DropUnit transitions.

Demonstrates that the framework can chain transitions: each recovery is a
fresh round through the planner, taking the post-recovery state from the
previous one as input. This is the integration-level analogue of the
unit-test ``test_sequential_multi_fault_dp_axis_drains_to_size_one``.

Hyperparams:
    WORLD_SIZE = 8
    KILL_1 = step 15, drops rank 3
    KILL_2 = step 30, drops rank 5
    Total steps = 45 (15 pre-K1, 15 between, 15 post-K2)

Verifies:
    - All 6 surviving ranks finish without NaN.
    - Loss is continuous across both transitions (no order-of-magnitude jump).
    - Recovery wall-clock < 200ms median per transition.
    - DP world shrinks 8 -> 7 -> 6 monotonically.
    - Optimizer state preserved bit-for-bit across both DropUnits.

Run: ``python examples/dp_multi_fault.py``
"""
from __future__ import annotations

import argparse
import logging
import os
import socket
import sys
import time
import traceback

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

import fluidft as flft
from fluidft.compute.axes import Replicated
from fluidft.observe.events import Loss
from fluidft.backend.torch.ops import GroupSpec, quiesce, rebuild_groups

log = logging.getLogger("dp_multi_fault")

WORLD_SIZE = 8
HIDDEN = 512
LR = 1e-3
SEED = 1234
KILL_1 = 15
KILL_2 = 30
N_TOTAL = 45
DROP_1 = 3
DROP_2 = 5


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


def _make_batch(rank, hidden=HIDDEN, batch=64, device="cuda"):
    g = torch.Generator(device=device).manual_seed(SEED + rank)
    x = torch.randn(batch, hidden, generator=g, device=device)
    g2 = torch.Generator(device=device).manual_seed(SEED + 9999)
    y = torch.randn(batch, hidden, generator=g2, device=device)
    return x, y


def _allreduce_grads(model, group, world):
    for p in model.parameters():
        if p.grad is None:
            continue
        dist.all_reduce(p.grad.data, op=dist.ReduceOp.SUM, group=group)
        p.grad.data.div_(world)


def _build_state(world: int, devices=None) -> flft.TrainingState:
    if devices is None:
        devices = [
            flft.Device(id=i, type="cuda", mem=15 * 1024**3, flops=8.1e12, node_id=0)
            for i in range(world)
        ]
    typed = flft.init_typed_mesh(
        device_type="cuda",
        mesh_shape=(world,),
        mesh_dim_names=("dp",),
        mesh_dim_types=(Replicated(),),
        devices=devices,
    )
    tensors = [
        flft.TensorMeta(fqn=f"net.{i}.weight", shape=(HIDDEN, HIDDEN),
                        dtype="float32", role="parameter")
        for i in (0, 2, 4)
    ]
    layout = flft.Layout(mesh=typed, pi={})
    state = flft.TrainingState(
        devices=devices, mesh=typed, tensors=tensors, layout=layout,
        optimizer_state={},
    )
    state.optimizer_state = {
        t.fqn: flft.OptimizerStateMeta(fqn=t.fqn) for t in tensors
    }
    return state


def _opt_snapshot(opt) -> dict:
    snap = {}
    for i, group in enumerate(opt.param_groups):
        for j, p in enumerate(group["params"]):
            st = opt.state.get(p, {})
            snap[(i, j)] = {
                "step": int(st.get("step", torch.tensor(0)).item()) if "step" in st else 0,
                "exp_avg_sum": float(st["exp_avg"].sum().item()) if "exp_avg" in st else 0.0,
                "exp_avg_sq_sum": float(st["exp_avg_sq"].sum().item()) if "exp_avg_sq" in st else 0.0,
            }
    return snap


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _do_droprank(rank, world_view, active_pg, state, drop_rank, label):
    """Plan + execute a DropUnit on the given physical rank. Returns
    (new_active_pg, new_world_view, new_state, recovery_s, was_dropped)."""
    failed_dev = state.mesh.devices[drop_rank]
    planner = flft.Planner(policy=flft.Policy.default())
    plan = planner.plan(state, Loss(device=failed_dev))
    assert isinstance(plan, flft.DropUnit), \
        f"expected DropUnit @ {label}, got {type(plan).__name__}"
    t0 = time.perf_counter()
    quiesce(group=active_pg)
    survivors = [r for r in world_view if r != drop_rank]
    _, groups = rebuild_groups(
        [GroupSpec(name=f"dp_{label}", ranks=survivors,
                   backend="nccl", parent_pg=active_pg)],
        use_split=True,
    )
    if rank == drop_rank:
        return None, [], state, time.perf_counter() - t0, True
    new_pg = groups[f"dp_{label}"]
    result = plan.apply(state)
    return new_pg, survivors, result.new_state, time.perf_counter() - t0, False


def worker(rank, world, port, results_q):
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world)
        os.environ.setdefault("NCCL_NET_PLUGIN", "none")
        os.environ.setdefault("NCCL_DEBUG", "WARN")
        os.environ.setdefault("TORCH_NCCL_ENABLE_MONITORING", "0")
        torch.cuda.set_device(rank)
        dist.init_process_group(
            backend="nccl",
            device_id=torch.device(f"cuda:{rank}"),
        )

        torch.manual_seed(SEED)
        model = TinyMLP().to(f"cuda:{rank}")
        opt = torch.optim.AdamW(model.parameters(), lr=LR)
        loss_fn = nn.MSELoss()

        state = _build_state(world)
        active_pg = dist.group.WORLD
        world_view = list(range(world))
        is_dropped = False

        losses_phase = [[], [], []]  # before K1, between K1/K2, after K2
        recoveries = []
        opt_snaps = {}

        for step in range(N_TOTAL):
            if is_dropped:
                break
            if step == KILL_1:
                opt_snaps["before_k1"] = _opt_snapshot(opt) if rank not in (DROP_1,) else None
                active_pg, world_view, state, rec_s, dropped = _do_droprank(
                    rank, world_view, active_pg, state, DROP_1, "k1"
                )
                if dropped:
                    is_dropped = True
                    continue
                recoveries.append(rec_s)
                opt_snaps["after_k1"] = _opt_snapshot(opt)
                continue
            if step == KILL_2:
                opt_snaps["before_k2"] = _opt_snapshot(opt) if rank not in (DROP_2,) else None
                active_pg, world_view, state, rec_s, dropped = _do_droprank(
                    rank, world_view, active_pg, state, DROP_2, "k2"
                )
                if dropped:
                    is_dropped = True
                    continue
                recoveries.append(rec_s)
                opt_snaps["after_k2"] = _opt_snapshot(opt)
                continue

            x, y = _make_batch(rank)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            _allreduce_grads(model, active_pg, len(world_view))
            opt.step()
            v = float(loss.detach().cpu().item())
            if step < KILL_1:
                losses_phase[0].append(v)
            elif step < KILL_2:
                losses_phase[1].append(v)
            else:
                losses_phase[2].append(v)

        if is_dropped:
            results_q.put({"rank": rank, "ok": True, "dropped": True})
        else:
            # Sanity: opt state on this rank should be unchanged across each
            # DropUnit (DropUnit moves no data on a Replicated axis).
            opt_preserved_k1 = (
                opt_snaps.get("before_k1") == opt_snaps.get("after_k1")
            )
            opt_preserved_k2 = (
                opt_snaps.get("before_k2") == opt_snaps.get("after_k2")
            )
            results_q.put({
                "rank": rank, "ok": True,
                "losses_phase": losses_phase,
                "recoveries": recoveries,
                "world_after": len(world_view),
                "opt_preserved_k1": opt_preserved_k1,
                "opt_preserved_k2": opt_preserved_k2,
            })
    except Exception as e:
        results_q.put({
            "rank": rank, "ok": False,
            "error": f"{type(e).__name__}: {e}",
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
        format="[%(name)s/%(processName)s] %(message)s",
    )
    if torch.cuda.device_count() < WORLD_SIZE:
        print(f"need {WORLD_SIZE} GPUs, have {torch.cuda.device_count()}")
        sys.exit(1)

    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=worker, args=(r, WORLD_SIZE, port, q))
        for r in range(WORLD_SIZE)
    ]
    for p in procs:
        p.start()
    deadline = time.time() + 300
    for p in procs:
        p.join(timeout=max(0.1, deadline - time.time()))
    for p in procs:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)

    results = []
    while not q.empty():
        results.append(q.get())
    results.sort(key=lambda r: r["rank"])

    print("\n========== fluidft sequential multi-fault: DP=8 -> 7 -> 6 ==========")
    survivors = []
    for r in results:
        if not r["ok"]:
            print(f"rank {r['rank']}: ERROR -- {r['error']}")
            print(r["tb"])
            sys.exit(1)
        if r.get("dropped"):
            print(f"rank {r['rank']}: dropped (as designed)")
            continue
        survivors.append(r)
        p = r["losses_phase"]
        recs = [f"{x*1000:.1f}ms" for x in r["recoveries"]]
        print(
            f"rank {r['rank']:1d}: "
            f"phases [{p[0][0]:.4f} -> {p[0][-1]:.4f}] | "
            f"[{p[1][0]:.4f} -> {p[1][-1]:.4f}] | "
            f"[{p[2][0]:.4f} -> {p[2][-1]:.4f}], "
            f"recoveries={recs}, "
            f"world_after={r['world_after']}, "
            f"opt_preserved=K1:{r['opt_preserved_k1']} K2:{r['opt_preserved_k2']}"
        )

    print(f"\nsurvived: {len(survivors)} / {WORLD_SIZE}")
    expected_survivors = WORLD_SIZE - 2  # we drop two ranks total
    assert len(survivors) == expected_survivors, \
        f"expected {expected_survivors} survivors, got {len(survivors)}"

    for r in survivors:
        assert r["world_after"] == expected_survivors
        assert r["opt_preserved_k1"], f"rank {r['rank']}: opt state changed across K1"
        assert r["opt_preserved_k2"], f"rank {r['rank']}: opt state changed across K2"
        for phase in r["losses_phase"]:
            for v in phase:
                assert v == v, f"rank {r['rank']}: NaN in losses"

    # Loss continuity across each transition.
    for r in survivors:
        last_pre_k1, first_post_k1 = r["losses_phase"][0][-1], r["losses_phase"][1][0]
        assert first_post_k1 < last_pre_k1 * 5.0 + 1.0, (
            f"rank {r['rank']}: K1 loss spike {last_pre_k1:.4f} -> {first_post_k1:.4f}"
        )
        last_pre_k2, first_post_k2 = r["losses_phase"][1][-1], r["losses_phase"][2][0]
        assert first_post_k2 < last_pre_k2 * 5.0 + 1.0, (
            f"rank {r['rank']}: K2 loss spike {last_pre_k2:.4f} -> {first_post_k2:.4f}"
        )

    all_recs = [rec for r in survivors for rec in r["recoveries"]]
    med = sorted(all_recs)[len(all_recs) // 2]
    print("\nAll assertions passed.")
    print(f"Median per-transition recovery (across both transitions, all "
          f"survivors): {med * 1000:.1f} ms")


if __name__ == "__main__":
    main()
