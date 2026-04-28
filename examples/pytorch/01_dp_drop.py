"""DP=8 -> 7 via DropUnit (PyTorch backend).

The paradigm-aligned rewrite of the older ``_deprecated/dp_only.py``. Same
scenario: eight ranks on NCCL, one is killed mid-training, survivors
continue on the smaller group via the ``DropUnit`` transition. The
substantive differences from the deprecated demo:

  * Training state is derived from the model via ``state_from_module``
    --- no hand-built ``TensorMeta`` list.
  * Recovery goes through ``PyTorchBackend`` (the Backend ABC), not raw
    ``quiesce`` / ``rebuild_groups`` calls in user code.
  * The training loop is one ``with session.boundary("step"):`` block
    that absorbs the fault event automatically.

What this shows: fault tolerance is a Layer-3 operation (the planner
picks DropUnit) executed via Layer 4 (the backend rebuilds the group).
Layers 1 and 2 are the data of the state and the event that fires.

Run:
    torchrun --nproc-per-node=8 examples/pytorch/01_dp_drop.py
    # or:
    python examples/pytorch/01_dp_drop.py    # self-spawns 8 workers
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
from fluidft.backend.torch import PyTorchBackend, state_from_module
from fluidft.backend.torch.ops import GroupSpec
from fluidft.observe.events import Loss

log = logging.getLogger("01_dp_drop")


# ---- Scenario config -----------------------------------------------------
WORLD_SIZE = 8
RANK_TO_DROP = 3
N_BEFORE = 20
N_AFTER = 20
KILL_STEP = N_BEFORE
HIDDEN = 512
LR = 1e-3
SEED = 1234


# ---- Tiny model ----------------------------------------------------------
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


def _make_batch(rank: int, hidden: int = HIDDEN, batch: int = 64):
    g = torch.Generator(device=f"cuda:{rank}").manual_seed(SEED + rank)
    x = torch.randn(batch, hidden, generator=g, device=f"cuda:{rank}")
    g2 = torch.Generator(device=f"cuda:{rank}").manual_seed(SEED + 9999)
    y = torch.randn(batch, hidden, generator=g2, device=f"cuda:{rank}")
    return x, y


def _allreduce_grads(model: nn.Module, group, world: int) -> None:
    for p in model.parameters():
        if p.grad is None:
            continue
        dist.all_reduce(p.grad.data, op=dist.ReduceOp.SUM, group=group)
        p.grad.data.div_(world)


# ---- Worker --------------------------------------------------------------
def worker(rank: int, world: int, port: int, results_q):
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world)
        os.environ.setdefault("TORCH_NCCL_ENABLE_MONITORING", "0")
        torch.cuda.set_device(rank)
        dist.init_process_group(backend="nccl",
                                device_id=torch.device(f"cuda:{rank}"))

        # --- Build model + optimizer --------------------------------------
        torch.manual_seed(SEED)
        model = TinyMLP().to(f"cuda:{rank}")
        opt = torch.optim.AdamW(model.parameters(), lr=LR)
        loss_fn = nn.MSELoss()

        # --- fluidft: derive the training state from the model -----------
        mesh = flft.init_typed_mesh(
            device_type="cuda",
            mesh_shape=(world,),
            mesh_dim_names=("dp",),
            mesh_dim_types=(Replicated(),),
            devices=[
                flft.Device(id=i, type="cuda", mem=15 * 1024**3,
                            flops=8.1e12, node_id=0)
                for i in range(world)
            ],
        )
        state = state_from_module(model, mesh, optimizer=opt)
        assert flft.validate(state).ok, "initial state failed validity"

        backend = PyTorchBackend(active_pg=dist.group.WORLD)
        session = flft.Session(state=state, policy=flft.Policy.default())

        active_pg = dist.group.WORLD
        active_world = world
        is_dropped = False

        for step in range(N_BEFORE + N_AFTER):
            if is_dropped:
                break

            # --- Inject the fault exactly once --------------------------
            # Fault handling is: run planner to pick the transition,
            # execute its op sequence through the Backend ABC, then
            # update the session's logical state.
            if step == KILL_STEP:
                failed_dev = session.state.mesh.devices[RANK_TO_DROP]
                plan = session.planner.plan(session.state, Loss(device=failed_dev))
                assert isinstance(plan, flft.DropUnit), \
                    f"expected DropUnit, got {type(plan).__name__}"

                # Layer 4 dispatch: ask the backend to realize the plan.
                backend.quiesce(group=active_pg)
                survivors = [r for r in range(world) if r != RANK_TO_DROP]
                groups = backend.rebuild_groups({
                    "specs": [GroupSpec(name="dp_after", ranks=survivors,
                                        backend="nccl", parent_pg=active_pg)],
                    "use_split": True,
                })

                if rank == RANK_TO_DROP:
                    is_dropped = True
                    continue

                active_pg = groups["dp_after"]
                active_world = len(survivors)
                # Update logical state.
                session.state = plan.apply(session.state).new_state
                continue

            # --- Normal training step (paradigm-aligned) ----------------
            # The boundary is the user-declared safe point where a fault,
            # if it fires, would be absorbed. For this demo we inject the
            # fault manually above, but in production a Detector would
            # emit a Loss event that Session.deliver routes here.
            with session.boundary("step"):
                x, y = _make_batch(rank)
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(x), y)
                loss.backward()
                _allreduce_grads(model, active_pg, active_world)
                opt.step()

        results_q.put({"rank": rank, "ok": True, "dropped": is_dropped,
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


# ---- Driver --------------------------------------------------------------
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
        p.join(timeout=300)
    for p in procs:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)

    results = []
    while not q.empty():
        results.append(q.get())
    results.sort(key=lambda r: r["rank"])

    print("\n========== fluidft PyTorch DropUnit example (paradigm API) ==========")
    for r in results:
        if not r["ok"]:
            print(f"rank {r['rank']}: ERROR -- {r['error']}")
            print(r["tb"])
            sys.exit(1)
        tag = "DROPPED" if r.get("dropped") else "SURVIVED"
        print(f"rank {r['rank']}: {tag}  world_after={r.get('world_after')}  "
              f"backend_ops={r.get('backend_ops')}")
    print("\nAll workers reported clean exit.")


if __name__ == "__main__":
    main()
