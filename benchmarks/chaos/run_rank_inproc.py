"""DP=8 trainer that uses the new pytorch-fluidft C++ callback for
sub-second peer detection.

Difference from `benchmarks/3way/run_fluidft.py` (the ckpt-restart trainer):
the C++ callback fires synchronously in the watchdog thread the moment
NCCL detects the peer death. The callback returns `HandledMode.SWALLOW`,
which tells PyTorch to skip the abort+throw, so the survivors keep their
GPU state and we drive recovery from Python.

Detection: ~1 ms (vs 80 s default, vs 363 ms with the PID supervisor)
Recovery:  ckpt-restart-style for now; the next step is to hook it up to
           a peer broadcast so survivors don't even reload from disk.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import threading
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed._fluidft as ft  # NEW: the patched-in seam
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
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--ckpt-every", type=int, default=4)
    return p.parse_args()


# Cross-thread signal: the watchdog thread sets `seam_fired` and the main
# thread breaks out of the training loop on its next iteration.
_seam_fired = threading.Event()
_seam_event_payload: dict = {}


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    pid_dir = out_dir / "pids"
    pid_dir.mkdir(parents=True, exist_ok=True)

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    (pid_dir / f"rank_{rank}.pid").write_text(str(os.getpid()))
    events_path = out_dir / f"rank_{rank}.jsonl"
    append_event(events_path, {"event": "boot", "rank": rank, "world": world,
                                "pid": os.getpid()})

    device = cuda_set_device(local_rank)
    torch.manual_seed(SEED)
    backend = "nccl" if device.startswith("cuda") else "gloo"
    dist.init_process_group(backend=backend,
                             timeout=datetime.timedelta(seconds=10))

    # Register the C++ callback. Fires from the NCCL watchdog thread when a
    # collective fails. Returning SWALLOW skips the abort+throw, so the
    # survivors retain their GPU state.
    def _on_collective_error(pg_desc: str, seq: int):
        observed_ts = time.time()
        _seam_event_payload.update({
            "event": "fluidft_seam_fired",
            "pg_desc": pg_desc,
            "seq": int(seq),
            "ts": observed_ts,
        })
        try:
            with events_path.open("a") as h:
                h.write(json.dumps(_seam_event_payload) + "\n")
        except Exception:
            pass
        _seam_fired.set()
        return ft.HandledMode.SWALLOW

    ft.set_exception_callback(_on_collective_error)
    append_event(events_path, {"event": "fluidft_seam_armed"})

    # Build model + dataset + DDP.
    model, optim, loader, _ = build_model_and_loader(
        device=device, rank=rank, world=world,
    )
    model = DDP(model, device_ids=[local_rank] if device.startswith("cuda") else None)
    base_model = model.module if isinstance(model, DDP) else model
    append_event(events_path, {"event": "model_ready"})

    # Resume-from-ckpt if one is sitting on disk.
    ckpt_path = out_dir / "ckpt.pt"
    start_step = 0
    if ckpt_path.exists():
        try:
            sd = torch.load(ckpt_path, map_location=device)
            base_model.load_state_dict(sd["model"])
            optim.load_state_dict(sd["optim"])
            start_step = int(sd.get("step", 0))
            append_event(events_path, {"event": "resumed_from_ckpt",
                                         "step": start_step})
        except Exception as exc:
            append_event(events_path, {"event": "ckpt_load_failed",
                                         "err": repr(exc)})

    losses: list[float] = []
    batches = iter(loader)
    exit_for_restart = False

    try:
        for step in range(start_step, args.steps):
            # Fast-path the seam: if it fired between steps, exit immediately.
            if _seam_fired.is_set():
                append_event(events_path, {"event": "seam_observed_in_loop",
                                             "step": step})
                exit_for_restart = True
                break
            try:
                batch = next(batches)
            except StopIteration:
                batches = iter(loader)
                batch = next(batches)
            batch = {k: v.to(device) for k, v in batch.items()}
            try:
                t0 = time.time()
                optim.zero_grad(set_to_none=True)
                out = model(**batch)
                out.loss.backward()
                optim.step()
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                losses.append(float(out.loss.detach().cpu()))
                append_event(events_path, {"event": "step_committed",
                                             "step": step,
                                             "loss": losses[-1],
                                             "wall_s": time.time() - t0})
            except RuntimeError as exc:
                # Stock NCCL error path (kSwallow already kept us alive, but
                # in case the callback wasn't reached yet, fall through).
                append_event(events_path, {"event": "collective_error",
                                             "step": step,
                                             "err": repr(exc)[:200]})
                exit_for_restart = True
                break

            if (step + 1) % args.ckpt_every == 0 and rank == 0:
                tmp = ckpt_path.with_suffix(".tmp")
                torch.save({"model": base_model.state_dict(),
                            "optim": optim.state_dict(),
                            "step": step + 1}, tmp)
                tmp.replace(ckpt_path)
                append_event(events_path, {"event": "ckpt_saved",
                                             "step": step + 1})
        else:
            exit_for_restart = False
    finally:
        ft.clear_exception_callback()
        try:
            dist.destroy_process_group()
        except Exception:
            pass
        append_event(events_path, {"event": "exit",
                                     "completed_steps": start_step + len(losses),
                                     "exit_for_restart": exit_for_restart,
                                     "seam_fired": _seam_fired.is_set()})
        if exit_for_restart:
            sys.exit(75)


if __name__ == "__main__":
    main()
