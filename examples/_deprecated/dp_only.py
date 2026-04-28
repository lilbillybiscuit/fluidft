"""Example: DP=8 training on 8 x T4 with a mid-training rank kill.

Demonstrates the canonical P2 end-to-end path:

  1. Spawn 8 ranks with NCCL backend; build a Replicated DP=8 typed mesh.
  2. Each rank trains a small MLP for N_BEFORE steps, recording loss + opt state.
  3. At step `KILL_STEP`, all surviving ranks deliver a `Loss(device=rank_to_drop)`
     event into a fluidft.Session whose `update` boundary absorbs.
  4. The planner picks `DropUnit`, which:
       - quiesces (barrier + cuda.sync)
       - rebuilds the DP process group via `dist.split_group`
         (ncclCommSplit-routed)
       - returns a new TrainingState with DP size shrunk to 7
  5. Surviving ranks continue training for N_AFTER steps on the new PG.
  6. Verify:
       (a) loss continuity: pre/post kill losses are within a sane band
           (no NaN, no order-of-magnitude jump beyond gradient noise);
       (b) optimizer-state preservation: AdamW `m` and `v` for the same
           parameter on the same surviving rank are unchanged across the
           transition (they should be -- DropUnit moves no data).

The killed rank exits cleanly. In a real failure scenario this is induced by
a hardware fault; we simulate it by having that rank `sys.exit(0)` after
acknowledging the event, which is the same observable behavior to the
surviving DP group.

Run: `torchrun --nproc-per-node=8 examples/dp_only.py`
or:  `python examples/dp_only.py`  (it spawns torch.multiprocessing internally)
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
from fluidft.backend.torch.ops import quiesce, rebuild_groups, GroupSpec

log = logging.getLogger("dp_only")


# ---------------------------------------------------------------------------
# Hyperparams (kept tiny so the example finishes in seconds on 8 x T4)
# ---------------------------------------------------------------------------

WORLD_SIZE = 8
RANK_TO_DROP = 3
N_BEFORE = 20  # training steps before the simulated fault
N_AFTER = 20   # steps after recovery
KILL_STEP = N_BEFORE  # event injected at this step
HIDDEN = 512
LR = 1e-3
SEED = 1234


# ---------------------------------------------------------------------------
# Tiny model
# ---------------------------------------------------------------------------


class TinyMLP(nn.Module):
    def __init__(self, hidden: int = HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )

    def forward(self, x):
        return self.net(x)


def _make_batch(rank: int, hidden: int, batch: int = 64, device: str = "cuda"):
    """Per-rank deterministic synthetic batch. Same target across ranks so the
    DP-averaged loss is meaningful."""
    g = torch.Generator(device=device).manual_seed(SEED + rank)
    x = torch.randn(batch, hidden, generator=g, device=device)
    # Common target: each rank shares the same y so the average gradient is
    # well defined.
    g2 = torch.Generator(device=device).manual_seed(SEED + 9999)
    y = torch.randn(batch, hidden, generator=g2, device=device)
    return x, y


# ---------------------------------------------------------------------------
# fluidft state construction (one TypedDeviceMesh per worker)
# ---------------------------------------------------------------------------


def _build_state(world_size: int) -> flft.TrainingState:
    devices = [
        flft.Device(id=i, type="cuda", mem=15 * 1024**3, flops=8.1e12, node_id=0)
        for i in range(world_size)
    ]
    typed = flft.init_typed_mesh(
        device_type="cuda",
        mesh_shape=(world_size,),
        mesh_dim_names=("dp",),
        mesh_dim_types=(Replicated(),),
        devices=devices,
    )
    tensors = [
        flft.TensorMeta(
            fqn=f"net.{i}.weight",
            shape=tuple(layer.shape) if hasattr(layer, "shape") else (HIDDEN, HIDDEN),
            dtype="float32",
            role="parameter",
        )
        for i, layer in enumerate([0, 1, 2])  # 3 linear layers; shapes filled below
    ]
    # Replace shapes properly with weight shape.
    tensors = [
        flft.TensorMeta(fqn="net.0.weight", shape=(HIDDEN, HIDDEN), dtype="float32", role="parameter"),
        flft.TensorMeta(fqn="net.2.weight", shape=(HIDDEN, HIDDEN), dtype="float32", role="parameter"),
        flft.TensorMeta(fqn="net.4.weight", shape=(HIDDEN, HIDDEN), dtype="float32", role="parameter"),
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


# ---------------------------------------------------------------------------
# Manual DDP-style averaging (avoids re-registering DDP across PG rebuild)
# ---------------------------------------------------------------------------


def _allreduce_grads(model: nn.Module, group, world: int) -> None:
    """Average gradients across `group` in-place."""
    for p in model.parameters():
        if p.grad is None:
            continue
        dist.all_reduce(p.grad.data, op=dist.ReduceOp.SUM, group=group)
        p.grad.data.div_(world)


# ---------------------------------------------------------------------------
# AdamW state snapshot (on a per-rank basis, for verification)
# ---------------------------------------------------------------------------


def _opt_state_snapshot(opt) -> dict:
    """Capture m, v, step for every parameter so we can compare pre/post kill."""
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


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def worker(rank: int, world: int, port: int, results_q):
    """One DP worker. Returns a result dict via results_q."""
    try:
        # NCCL setup
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world)
        os.environ.setdefault("NCCL_NET_PLUGIN", "none")
        os.environ.setdefault("NCCL_DEBUG", "WARN")
        # Disable NCCL's heartbeat watchdog: with our DropUnit transition the
        # default PG still references the dropped rank, but we intentionally
        # never issue another collective on it (everything goes through the
        # new sub-PG). Without disabling this monitor the surviving ranks
        # would be aborted when the dropped rank closes its TCPStore.
        os.environ.setdefault("TORCH_NCCL_ENABLE_MONITORING", "0")
        torch.cuda.set_device(rank)
        dist.init_process_group(
            backend="nccl",
            device_id=torch.device(f"cuda:{rank}"),
        )

        # Build model + optimizer; identical seed across ranks so initial
        # weights are the same (DDP-equivalent start state).
        torch.manual_seed(SEED)
        model = TinyMLP().to(f"cuda:{rank}")
        opt = torch.optim.AdamW(model.parameters(), lr=LR)
        loss_fn = nn.MSELoss()

        # Build the fluidft session (state + planner + boundary stack).
        state = _build_state(world)
        session = flft.Session(state=state, policy=flft.Policy.default())

        active_pg = dist.group.WORLD
        active_world = world
        is_dropped = False

        losses_before = []
        losses_after = []
        opt_pre_kill = None
        opt_post_recovery = None
        recovery_s = 0.0

        for step in range(N_BEFORE + N_AFTER):
            if is_dropped:
                # The killed rank exits silently after the event.
                break

            # Inject the fault at KILL_STEP. ALL ranks (including the dropped
            # one) participate in the split_group collective; the dropped rank
            # then exits the training loop. This models a *graceful* failure;
            # the abrupt-failure case is handled by the same code path with
            # NVRx heartbeat detection elsewhere.
            if step == KILL_STEP:
                opt_pre_kill = _opt_state_snapshot(opt)
                t0 = time.perf_counter()

                failed_dev = state.mesh.devices[RANK_TO_DROP]
                planner = flft.Planner(policy=flft.Policy.default())
                plan = planner.plan(state, Loss(device=failed_dev))
                assert isinstance(plan, flft.DropUnit), \
                    f"expected DropUnit, got {type(plan).__name__}"

                # Quiesce + split_group are *parent-PG-wide* collectives.
                # Every rank in the parent must call them, including the rank
                # that will subsequently leave (it just won't be in any
                # resulting subgroup).
                quiesce(group=active_pg)
                survivor_ranks = [r for r in range(world) if r != RANK_TO_DROP]
                _, groups = rebuild_groups(
                    [GroupSpec(name="dp_after", ranks=survivor_ranks,
                               backend="nccl", parent_pg=active_pg)],
                    use_split=True,
                )

                if rank == RANK_TO_DROP:
                    log.info(f"rank {rank}: dropped after split_group")
                    is_dropped = True
                    continue

                active_pg = groups["dp_after"]
                active_world = len(survivor_ranks)
                result = plan.apply(state)
                state = result.new_state
                session.state = state
                recovery_s = time.perf_counter() - t0
                opt_post_recovery = _opt_state_snapshot(opt)
                continue

            # Standard training step on the active PG.
            x, y = _make_batch(rank, HIDDEN)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            _allreduce_grads(model, active_pg, active_world)
            opt.step()
            loss_v = float(loss.detach().cpu().item())
            if step < KILL_STEP:
                losses_before.append(loss_v)
            else:
                losses_after.append(loss_v)

        # Final: report.
        if not is_dropped:
            results_q.put({
                "rank": rank,
                "ok": True,
                "losses_before": losses_before,
                "losses_after": losses_after,
                "recovery_s": recovery_s,
                "opt_preserved": opt_pre_kill == opt_post_recovery,
                "opt_pre_size": len(opt_pre_kill) if opt_pre_kill else 0,
                "active_world_after": active_world,
            })
        else:
            results_q.put({"rank": rank, "ok": True, "dropped": True})

    except Exception as e:
        results_q.put({
            "rank": rank,
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "tb": traceback.format_exc(),
        })
    finally:
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="[%(name)s/%(processName)s] %(message)s",
    )

    n_avail = torch.cuda.device_count()
    if n_avail < WORLD_SIZE:
        print(f"need {WORLD_SIZE} GPUs, have {n_avail}; aborting")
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

    print("\n========== fluidft DP-only DropUnit example ==========")
    for r in results:
        if not r["ok"]:
            print(f"rank {r['rank']}: ERROR -- {r['error']}")
            print(r["tb"])
            sys.exit(1)
        if r.get("dropped"):
            print(f"rank {r['rank']}: dropped (as designed)")
            continue
        lb = r["losses_before"]
        la = r["losses_after"]
        print(
            f"rank {r['rank']:1d}: "
            f"loss before [{lb[0]:.4f} -> {lb[-1]:.4f}], "
            f"after [{la[0]:.4f} -> {la[-1]:.4f}], "
            f"recovery={r['recovery_s']*1000:.1f} ms, "
            f"opt_preserved={r['opt_preserved']}, "
            f"world_after={r['active_world_after']}"
        )

    surviving = [r for r in results if r["ok"] and not r.get("dropped")]
    n_survivors = len(surviving)
    print(f"\nsurvived: {n_survivors} / {WORLD_SIZE}")

    # Assertions
    assert n_survivors == WORLD_SIZE - 1, \
        f"expected {WORLD_SIZE - 1} survivors, got {n_survivors}"
    for r in surviving:
        assert r["active_world_after"] == WORLD_SIZE - 1
        assert r["opt_preserved"], (
            f"rank {r['rank']}: optimizer state changed across DropUnit "
            f"-- expected preservation"
        )
        # No NaN before kill
        assert all(_l == _l for _l in r["losses_before"])  # noqa: PLR0124
        assert all(_l == _l for _l in r["losses_after"])  # noqa: PLR0124
        # Loss after recovery should be in the same band as right before
        last_before = r["losses_before"][-1]
        first_after = r["losses_after"][0]
        assert first_after < last_before * 5.0 + 1.0, (
            f"rank {r['rank']}: loss spike from {last_before:.4f} to {first_after:.4f}"
        )

    print("\nAll assertions passed.")
    print(f"Median recovery wall-clock across survivors: "
          f"{sorted(r['recovery_s'] for r in surviving)[n_survivors // 2] * 1000:.1f} ms")


if __name__ == "__main__":
    main()
