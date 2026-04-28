"""DP=3 -> 4 via Grow (PyTorch backend).

A spare device joins an already-running DP training job. The paradigm-
aligned rewrite of the launcher-orchestrated ``_deprecated/dp_grow.py``
--- stripped down to the core transition without the full elastic
launcher choreography.

Scenario:
    Phase 1 (steps 0..9):   active = {0, 1, 2}         (DP=3, rank 3 parked)
    Phase 2 (step 10):      Join event for rank 3 arrives
    Phase 3 (steps 10..19): active = {0, 1, 2, 3}      (DP=4 after Grow)

What this shows: ``Grow`` on a Replicated axis is symmetric to
``DropUnit`` --- the new rank joins an existing process group, and a
``broadcast_state`` op seeds it from an existing peer. No data movement
on the surviving replicas.

For the full elastic-launcher orchestration (spare pool, role arbiter,
dynamic join via IPC), see ``_deprecated/dp_grow.py``. That demo
exercises the same transition in a more realistic failure scenario.

Run:
    torchrun --nproc-per-node=4 examples/pytorch/02_dp_grow.py
    # or:
    python examples/pytorch/02_dp_grow.py
"""

from __future__ import annotations

import argparse
import logging
import os
import socket
import sys
import traceback

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

import fluidft as flft
from fluidft.compute.axes import Replicated
from fluidft.backend.torch import PyTorchBackend, state_from_module
from fluidft.backend.torch.ops import GroupSpec
from fluidft.observe.events import Join

log = logging.getLogger("02_dp_grow")


WORLD_SIZE = 4
INITIAL_ACTIVE = 3       # ranks {0,1,2}
NEW_JOINER = 3           # rank 3 joins at GROW_STEP
N_BEFORE = 10
N_AFTER = 10
GROW_STEP = N_BEFORE
HIDDEN = 256
LR = 1e-3
SEED = 1234


class TinyMLP(nn.Module):
    def __init__(self, hidden: int = HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),
        )

    def forward(self, x):
        return self.net(x)


def _batch(rank: int, world: int):
    g = torch.Generator(device=f"cuda:{rank}").manual_seed(SEED + rank)
    x = torch.randn(32, HIDDEN, generator=g, device=f"cuda:{rank}")
    g2 = torch.Generator(device=f"cuda:{rank}").manual_seed(SEED + 9999)
    y = torch.randn(32, HIDDEN, generator=g2, device=f"cuda:{rank}")
    return x, y


def _allreduce(model: nn.Module, group, world: int) -> None:
    for p in model.parameters():
        if p.grad is None:
            continue
        dist.all_reduce(p.grad.data, op=dist.ReduceOp.SUM, group=group)
        p.grad.data.div_(world)


def _broadcast_model(model: nn.Module, src: int, group) -> None:
    """Seed a newly-joined rank with the source rank's parameters."""
    for p in model.parameters():
        dist.broadcast(p.data, src=src, group=group)


def worker(rank: int, world: int, port: int, results_q):
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world)
        torch.cuda.set_device(rank)
        dist.init_process_group(backend="nccl",
                                device_id=torch.device(f"cuda:{rank}"))

        torch.manual_seed(SEED)
        model = TinyMLP().to(f"cuda:{rank}")
        opt = torch.optim.AdamW(model.parameters(), lr=LR)
        loss_fn = nn.MSELoss()

        # Build the *initial* mesh at DP=3 (rank NEW_JOINER is parked).
        initial_ranks = [r for r in range(world) if r != NEW_JOINER]
        initial_pg = dist.new_group(ranks=initial_ranks, backend="nccl")

        devices_initial = [
            flft.Device(id=r, type="cuda", mem=15 * 1024**3,
                        flops=8.1e12, node_id=0)
            for r in initial_ranks
        ]
        mesh = flft.init_typed_mesh(
            device_type="cuda",
            mesh_shape=(INITIAL_ACTIVE,),
            mesh_dim_names=("dp",),
            mesh_dim_types=(Replicated(),),
            devices=devices_initial,
        )
        state = state_from_module(model, mesh, optimizer=opt)
        assert flft.validate(state).ok

        backend = PyTorchBackend(active_pg=initial_pg)
        session = flft.Session(state=state, policy=flft.Policy.default())

        active_pg = initial_pg
        active_world = INITIAL_ACTIVE

        for step in range(N_BEFORE + N_AFTER):
            # Spare rank sits idle until the Join event fires.
            if step < GROW_STEP and rank == NEW_JOINER:
                continue

            # ---- Trigger the Grow transition at GROW_STEP ----
            if step == GROW_STEP:
                new_device = flft.Device(
                    id=NEW_JOINER, type="cuda", mem=15 * 1024**3,
                    flops=8.1e12, node_id=0,
                )
                plan = session.planner.plan(
                    session.state,
                    Join(device=new_device),
                )
                assert isinstance(plan, flft.Grow), (
                    f"expected Grow, got {type(plan).__name__}"
                )

                # Backend ABC: rebuild the group to include the joiner,
                # then broadcast the source rank's state to it.
                all_ranks = list(range(world))
                backend.quiesce(group=active_pg if rank != NEW_JOINER else None)
                groups = backend.rebuild_groups({
                    "specs": [GroupSpec(
                        name="dp_after",
                        ranks=all_ranks,
                        backend="nccl",
                        parent_pg=None,       # can't split into a superset
                    )],
                    "use_split": False,
                })
                active_pg = groups["dp_after"]
                active_world = len(all_ranks)

                # Seed the joiner's parameters from rank 0.
                _broadcast_model(model, src=0, group=active_pg)
                backend.broadcast_state(
                    tensor=session.state.tensors[0],
                    src_rank=0,
                    dst_ranks=[NEW_JOINER],
                )

                session.state = plan.apply(session.state).new_state
                continue

            # ---- Normal step ----
            with session.boundary("step"):
                x, y = _batch(rank, active_world)
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(x), y)
                loss.backward()
                _allreduce(model, active_pg, active_world)
                opt.step()

        results_q.put({"rank": rank, "ok": True,
                       "world_after": active_world,
                       "backend_ops": [n for n, _ in backend.op_log]})

    except Exception as e:
        results_q.put({"rank": rank, "ok": False,
                       "error": f"{type(e).__name__}: {e}",
                       "tb": traceback.format_exc()})
    finally:
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass


def _free_port() -> int:
    s = socket.socket(); s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]; s.close(); return p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="[%(name)s/%(processName)s] %(message)s")

    if torch.cuda.device_count() < WORLD_SIZE:
        print(f"need {WORLD_SIZE} GPUs, have {torch.cuda.device_count()}")
        sys.exit(1)

    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, WORLD_SIZE, port, q))
             for r in range(WORLD_SIZE)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=180)

    results = []
    while not q.empty():
        results.append(q.get())
    results.sort(key=lambda r: r["rank"])

    print("\n========== fluidft PyTorch Grow example (paradigm API) ==========")
    for r in results:
        if not r["ok"]:
            print(f"rank {r['rank']}: ERROR -- {r['error']}")
            print(r["tb"])
            sys.exit(1)
        print(f"rank {r['rank']}: OK  world_after={r.get('world_after')}  "
              f"backend_ops={r.get('backend_ops')}")
    print("\nAll workers reported clean exit.")


if __name__ == "__main__":
    main()
