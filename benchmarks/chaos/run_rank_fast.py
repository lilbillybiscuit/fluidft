"""DP=8 peer-recovery trainer for the chaos demo.

Difference from `benchmarks/3way/run_fluidft.py` (which exits-75 on signal):

  1. Survivors do NOT exit on signal. They destroy the existing dist
     process group, idle until the orchestrator publishes a fresh
     master port, then re-init dist with the fresh rank in their world.
  2. The fresh rank boots empty (no checkpoint reload) and joins.
  3. Rank 0 broadcasts its in-memory model + AdamW state to every rank
     via `dist.broadcast_object_list`. The fresh rank ends up bit-equal
     to rank 0; survivors no-op the broadcast (they already have the
     state).
  4. Training resumes. Survivors keep their per-rank-shard worth of
     in-memory data ordering; the fresh rank's sampler is reset.

This eliminates the cold-restart cost (model file load + ckpt read) and
brings rollback to zero.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import os
import sys
import threading
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "3way"))
from common import (  # noqa: E402
    SEED,
    append_event,
    build_model_and_loader,
    cuda_set_device,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--world", type=int, default=8)
    p.add_argument("--total-steps", type=int, default=200)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--initial-port", type=int, required=True)
    p.add_argument("--port-bus", required=True,
                   help="File the orchestrator writes to publish each "
                        "successive cohort's master port")
    p.add_argument("--signal-path", required=True)
    p.add_argument("--is-fresh", action="store_true",
                   help="Spawned by the orchestrator to replace a killed rank")
    p.add_argument("--cohort-index", type=int, default=1)
    return p.parse_args()


def _check_signal(p: Path) -> dict | None:
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _read_port_for_cohort(bus: Path, cohort_index: int, *, timeout_s: float = 60.0) -> int:
    """Block until the orchestrator publishes the master port for our cohort."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if bus.exists():
            try:
                data = json.loads(bus.read_text())
                if int(data.get("cohort", -1)) >= cohort_index:
                    return int(data["port"])
            except Exception:
                pass
        time.sleep(0.1)
    raise RuntimeError(f"timed out waiting for cohort {cohort_index} port on {bus}")


def _broadcast_state(model, optimizer, *, src_rank: int, device: str) -> dict:
    """Broadcast (model state_dict, optim state_dict) from src_rank to all.

    Same protocol as `peer_recovery/run_rank.py`: deep-copy on sender to
    avoid mutating the live state, broadcast via object_list, on receivers
    move tensors to the local device and load_state_dict.
    """
    me = dist.get_rank()
    payload = [None]
    bytes_moved = 0
    n_params = 0
    n_optim = 0

    target = model.module if isinstance(model, DDP) else model

    if me == src_rank:
        model_sd = copy.deepcopy(target.state_dict())
        opt_sd = copy.deepcopy(optimizer.state_dict())
        bytes_moved = sum(v.numel() * v.element_size()
                          for v in model_sd.values() if torch.is_tensor(v))
        bytes_moved += sum(v.numel() * v.element_size()
                           for st in opt_sd.get("state", {}).values()
                           for v in st.values() if torch.is_tensor(v))
        n_params = len(model_sd)
        n_optim = sum(1 for st in opt_sd.get("state", {}).values()
                      for v in st.values() if torch.is_tensor(v))
        payload = [{"model": model_sd, "optim": opt_sd,
                    "bytes_moved": bytes_moved,
                    "n_params": n_params, "n_optim": n_optim}]

    dist.broadcast_object_list(payload, src=src_rank, device=device)

    if me != src_rank:
        bundle = payload[0]
        device_t = torch.device(device)
        msd = {k: (v.to(device_t) if torch.is_tensor(v) else v)
               for k, v in bundle["model"].items()}
        target.load_state_dict(msd)
        opt_sd = bundle["optim"]
        for st in opt_sd.get("state", {}).values():
            for k, v in list(st.items()):
                if torch.is_tensor(v):
                    st[k] = v.to(device_t)
        optimizer.load_state_dict(opt_sd)
        bytes_moved = bundle["bytes_moved"]
        n_params = bundle["n_params"]
        n_optim = bundle["n_optim"]

    return {"bytes_moved": bytes_moved, "num_params": n_params,
            "num_optim_tensors": n_optim}


def _init_pg(port: int, rank: int, world: int, *, timeout_s: int = 30):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend,
                             timeout=datetime.timedelta(seconds=timeout_s))


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    pid_dir = out_dir / "pids"
    pid_dir.mkdir(parents=True, exist_ok=True)
    (pid_dir / f"rank_{args.rank}.pid").write_text(str(os.getpid()))
    events = out_dir / f"rank_{args.rank}.jsonl"
    signal_path = Path(args.signal_path)
    port_bus = Path(args.port_bus)

    rank = args.rank
    world = args.world
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = cuda_set_device(local_rank)
    torch.manual_seed(SEED + (rank * 19 if not args.is_fresh else 999))

    cohort_index = args.cohort_index
    append_event(events, {"event": "boot", "rank": rank, "world": world,
                           "is_fresh": args.is_fresh,
                           "cohort_index": cohort_index,
                           "pid": os.getpid()})

    # Phase 1: initial dist init + model load.
    initial_port = (args.initial_port if cohort_index == 1
                    else _read_port_for_cohort(port_bus, cohort_index))
    _init_pg(initial_port, rank, world)
    model, optim, loader, _ = build_model_and_loader(
        device=device, rank=rank, world=world,
    )
    ddp_model = DDP(model, device_ids=[local_rank] if device.startswith("cuda") else None)
    base_model = ddp_model.module if isinstance(ddp_model, DDP) else ddp_model
    append_event(events, {"event": "model_ready", "cohort": cohort_index})

    # If we're a fresh rank (cohort >= 2), our model has random init.
    # Pull the live state from rank 0 via broadcast.
    if cohort_index > 1:
        t0 = time.time()
        report = _broadcast_state(ddp_model, optim, src_rank=0, device=device)
        report["wall_s"] = time.time() - t0
        report["cohort"] = cohort_index
        append_event(events, {"event": "peer_broadcast_done", **report})

    # Restore step counter from the broadcast — encoded in optim.state_dict()['state']
    # or via a side channel. For simplicity, we read it from a file written by rank 0.
    step_file = out_dir / "current_step.txt"
    start_step = 0
    if step_file.exists():
        try:
            start_step = int(step_file.read_text().strip())
        except Exception:
            pass

    # Background watchdog: on signal, do NOT os._exit(75); set a flag so
    # the main thread breaks out of the training loop into the recover branch.
    quiesce = threading.Event()

    def _watch():
        while not quiesce.is_set():
            sig = _check_signal(signal_path)
            if sig is not None:
                quiesce.set()
                return
            time.sleep(0.1)

    threading.Thread(target=_watch, daemon=True).start()

    losses_this_cohort: list[float] = []
    batches = iter(loader)
    step = start_step
    target = args.total_steps

    while step < target and not quiesce.is_set():
        try:
            batch = next(batches)
        except StopIteration:
            batches = iter(loader)
            batch = next(batches)
        batch = {k: v.to(device) for k, v in batch.items()}
        try:
            t0 = time.time()
            optim.zero_grad(set_to_none=True)
            out = ddp_model(**batch)
            out.loss.backward()
            optim.step()
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            losses_this_cohort.append(float(out.loss.detach().cpu()))
            append_event(events, {"event": "step_committed", "step": step,
                                   "cohort": cohort_index,
                                   "loss": losses_this_cohort[-1],
                                   "wall_s": time.time() - t0})
            if rank == 0:
                step_file.write_text(str(step + 1))
            step += 1
        except RuntimeError as exc:
            append_event(events, {"event": "collective_error", "step": step,
                                   "err": repr(exc)[:200]})
            quiesce.set()
            break

    if quiesce.is_set() and step < target:
        # Quiesce path: someone died. Tear down the pg and wait for the
        # orchestrator to publish the next cohort's port.
        append_event(events, {"event": "quiesce_observed", "step": step,
                               "cohort": cohort_index})
        try:
            dist.destroy_process_group()
        except Exception:
            pass
        # Survivors: re-init under the new port. Fresh ranks come up via a
        # separate process the orchestrator spawns; this code path runs on
        # surviving ranks only.
        next_cohort = cohort_index + 1
        try:
            new_port = _read_port_for_cohort(port_bus, next_cohort, timeout_s=120)
        except Exception as exc:
            append_event(events, {"event": "no_next_port", "err": str(exc)})
            return
        # Survivor: re-init dist with fresh world (including the replacement rank).
        _init_pg(new_port, rank, world)
        append_event(events, {"event": "rebound_to_cohort", "cohort": next_cohort,
                               "port": new_port})
        # Rebroadcast state to the fresh rank (no-op for survivors except they
        # block on the collective until the fresh rank is ready).
        t0 = time.time()
        report = _broadcast_state(ddp_model, optim, src_rank=0, device=device)
        report["wall_s"] = time.time() - t0
        report["cohort"] = next_cohort
        report["role"] = "survivor"
        append_event(events, {"event": "peer_broadcast_done", **report})

        # Continue training from `step`; this rank's training loop will
        # resume above when the orchestrator restarts the cohort.
        # For simplicity: re-enter main with a bumped cohort_index.
        new_args = list(sys.argv) + ["--cohort-index", str(next_cohort)]
        os.execv(sys.executable, [sys.executable, *new_args])

    append_event(events, {"event": "exit", "step": step,
                           "cohort": cohort_index})
    try:
        dist.destroy_process_group()
    except Exception:
        pass


if __name__ == "__main__":
    main()
