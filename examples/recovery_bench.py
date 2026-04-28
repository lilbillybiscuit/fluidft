"""Side-by-side recovery benchmark: NVRx vs TorchFT vs fluidft.

Same model, same DP=8 mesh, same fault (kill rank 3 at step 20). For each
strategy we report:

  - recovery wall-clock (median across surviving ranks);
  - steps lost (NVRx loses up to ckpt_every; TorchFT/fluidft lose 0);
  - bytes moved during recovery;
  - whether the optimizer state was preserved (fluidft + TorchFT yes; NVRx
    no -- it reloads from disk);
  - the loss curve before/after the kill (sanity check that the strategy
    actually resumes training).

Output:
  - Plaintext table to stdout.
  - JSON file at runs/recovery_bench_<TIMESTAMP>.json for the writeup.

Run: ``python examples/recovery_bench.py``  (8x T4 required)

The three strategies are sequenced in the same Python process (each spawns
its own group of 8 worker processes), so totals on an idle machine come in
under ~3 minutes.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import statistics
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

import fluidft as flft
from fluidft.compute.axes import Replicated
from fluidft.baselines import (
    BaselineResult,
    CkptRestart,
    FluidftPlanned,
    TorchFTDrop,
)
from typing import Optional

from fluidft.baselines.strategies import HandleResult, TrainingCtx

log = logging.getLogger("recovery_bench")

WORLD_SIZE = 8
RANK_TO_DROP = 3
N_BEFORE = 23  # kill at step 23, after the step-20 checkpoint -- 3 steps lost for NVRx
N_AFTER = 20
KILL_STEP = N_BEFORE
HIDDEN = 512
LR = 1e-3
SEED = 1234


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


def _make_batch(rank, hidden, batch=64, device="cuda"):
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


def _build_state(world):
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
        flft.TensorMeta(fqn="net.0.weight", shape=(HIDDEN, HIDDEN),
                        dtype="float32", role="parameter"),
        flft.TensorMeta(fqn="net.2.weight", shape=(HIDDEN, HIDDEN),
                        dtype="float32", role="parameter"),
        flft.TensorMeta(fqn="net.4.weight", shape=(HIDDEN, HIDDEN),
                        dtype="float32", role="parameter"),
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


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _make_strategy(name: str):
    if name == "nvrx_ckpt_restart":
        return CkptRestart(ckpt_every=5)
    if name == "torchft_drop":
        return TorchFTDrop()
    if name == "fluidft_planned":
        # state is filled in inside the worker so each rank gets its own
        return FluidftPlanned()
    raise ValueError(name)


def worker(rank, world, port, strategy_name, results_q):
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

        def rebuild_optimizer(m):
            nonlocal opt
            opt = torch.optim.AdamW(m.parameters(), lr=LR)

        strategy = _make_strategy(strategy_name)
        state = _build_state(world)
        if isinstance(strategy, FluidftPlanned):
            strategy.state = state
            strategy.session = flft.Session(state=state, policy=flft.Policy.default())

        ctx = TrainingCtx(
            rank=rank, world_size=world,
            active_pg=dist.group.WORLD, active_world=world,
        )

        losses_before, losses_after = [], []
        recovery_s = 0.0
        steps_lost = 0
        bytes_moved = 0
        rebuilt_optimizer = False
        last_hr: Optional[HandleResult] = None

        for step in range(N_BEFORE + N_AFTER):
            if ctx.is_dropped:
                break
            ctx.extra["step"] = step
            strategy.maybe_checkpoint(step, ctx, model, opt)
            if step == KILL_STEP:
                hr: HandleResult = strategy.handle_fault(
                    ctx, RANK_TO_DROP,
                    model=model, optimizer=opt,
                    rebuild_optimizer_fn=rebuild_optimizer,
                )
                ctx = hr.new_ctx
                recovery_s = hr.recovery_s
                steps_lost = hr.steps_lost
                bytes_moved = hr.bytes_moved
                rebuilt_optimizer = hr.rebuilt_optimizer
                last_hr = hr
                if ctx.is_dropped:
                    continue
                continue

            x, y = _make_batch(rank, HIDDEN)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            _allreduce_grads(model, ctx.active_pg, ctx.active_world)
            opt.step()
            v = float(loss.detach().cpu().item())
            (losses_before if step < KILL_STEP else losses_after).append(v)

        stage_kwargs = (
            {
                "quiesce_s": last_hr.quiesce_s,
                "rebuild_pg_s": last_hr.rebuild_pg_s,
                "redistribute_s": last_hr.redistribute_s,
                "migrate_opt_s": last_hr.migrate_opt_s,
                "ckpt_load_s": last_hr.ckpt_load_s,
                "pg_reinit_s": last_hr.pg_reinit_s,
                "supported": last_hr.supported,
            }
            if last_hr is not None
            else {}
        )
        if ctx.is_dropped:
            results_q.put(BaselineResult(
                rank=rank, strategy=strategy_name, ok=True, dropped=True,
                **stage_kwargs,
            ).__dict__)
        else:
            results_q.put(BaselineResult(
                rank=rank, strategy=strategy_name, ok=True,
                losses_before=losses_before,
                losses_after=losses_after,
                recovery_s=recovery_s, steps_lost=steps_lost,
                bytes_moved=bytes_moved,
                rebuilt_optimizer=rebuilt_optimizer,
                active_world_after=ctx.active_world,
                **stage_kwargs,
            ).__dict__)
    except Exception as e:
        results_q.put(BaselineResult(
            rank=rank, strategy=strategy_name, ok=False,
            error=f"{type(e).__name__}: {e}", notes=traceback.format_exc(),
        ).__dict__)
    finally:
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass


def run_strategy(strategy_name: str, *, timeout_s: int = 180) -> list[dict]:
    """Spawn 8 workers running ``strategy_name`` and gather their results."""
    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=worker, args=(r, WORLD_SIZE, port, strategy_name, q))
        for r in range(WORLD_SIZE)
    ]
    for p in procs:
        p.start()
    deadline = time.time() + timeout_s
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
    return results


def summarize(results: list[dict]) -> dict:
    survivors = [r for r in results if r["ok"] and not r["dropped"]]
    n_surv = len(survivors)
    if n_surv == 0:
        return {"survivors": 0}
    rec = sorted(r["recovery_s"] for r in survivors)
    losses_after = [r["losses_after"] for r in survivors if r["losses_after"]]
    first_after = [la[0] for la in losses_after] if losses_after else [float("nan")]
    last_before = [r["losses_before"][-1] for r in survivors if r["losses_before"]]
    final_after = [la[-1] for la in losses_after] if losses_after else [float("nan")]
    return {
        "survivors": n_surv,
        "recovery_ms_median": rec[n_surv // 2] * 1000,
        "recovery_ms_min": rec[0] * 1000,
        "recovery_ms_max": rec[-1] * 1000,
        "steps_lost": survivors[0]["steps_lost"],
        "bytes_moved": survivors[0]["bytes_moved"],
        "rebuilt_optimizer": survivors[0]["rebuilt_optimizer"],
        "loss_last_before_mean": (
            statistics.mean(last_before) if last_before else float("nan")
        ),
        "loss_first_after_mean": (
            statistics.mean(first_after) if first_after else float("nan")
        ),
        "loss_final_mean": (
            statistics.mean(final_after) if final_after else float("nan")
        ),
        "active_world_after": survivors[0]["active_world_after"],
        "quiesce_ms_median": statistics.median(
            r["quiesce_s"] for r in survivors) * 1000,
        "rebuild_pg_ms_median": statistics.median(
            r["rebuild_pg_s"] for r in survivors) * 1000,
        "redistribute_ms_median": statistics.median(
            r["redistribute_s"] for r in survivors) * 1000,
        "migrate_opt_ms_median": statistics.median(
            r["migrate_opt_s"] for r in survivors) * 1000,
        "ckpt_load_ms_median": statistics.median(
            r["ckpt_load_s"] for r in survivors) * 1000,
        "pg_reinit_ms_median": statistics.median(
            r["pg_reinit_s"] for r in survivors) * 1000,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategies", nargs="+",
                        default=["nvrx_ckpt_restart", "torchft_drop", "fluidft_planned"])
    parser.add_argument("--out", type=str,
                        default=f"runs/recovery_bench_{int(time.time())}.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="[%(name)s/%(processName)s] %(message)s")

    if torch.cuda.device_count() < WORLD_SIZE:
        print(f"need {WORLD_SIZE} GPUs, have {torch.cuda.device_count()}")
        sys.exit(1)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    blob = {"hyperparams": {
        "world_size": WORLD_SIZE, "rank_to_drop": RANK_TO_DROP,
        "n_before": N_BEFORE, "n_after": N_AFTER, "hidden": HIDDEN, "lr": LR,
        "kill_step": KILL_STEP,
    }, "results": {}}

    for s in args.strategies:
        print(f"\n========== running strategy: {s} ==========")
        results = run_strategy(s)
        for r in results:
            tag = "DROPPED" if r.get("dropped") else (
                "OK" if r["ok"] else f"FAIL: {r['error']}"
            )
            print(f"  rank {r['rank']}: {tag}")
        summary = summarize(results)
        blob["results"][s] = {"per_rank": results, "summary": summary}
        print(f"  -> summary: {json.dumps(summary, indent=2)}")

    with open(args.out, "w") as f:
        json.dump(blob, f, indent=2)
    print(f"\nfull results written to {args.out}")

    print("\n========== Comparison table ==========")
    cols = ["strategy", "recovery_ms (med)", "steps_lost", "loss_after",
            "world_after", "rebuilt_opt"]
    print("  ".join(f"{c:>22s}" for c in cols))
    for s in args.strategies:
        sm = blob["results"][s]["summary"]
        if not sm or sm.get("survivors", 0) == 0:
            print(f"  {s:>22s}: no survivors")
            continue
        print("  ".join([
            f"{s:>22s}",
            f"{sm['recovery_ms_median']:>22.1f}",
            f"{sm['steps_lost']:>22d}",
            f"{sm['loss_first_after_mean']:>22.4f}",
            f"{sm['active_world_after']:>22d}",
            f"{str(sm['rebuilt_optimizer']):>22s}",
        ]))


if __name__ == "__main__":
    main()
