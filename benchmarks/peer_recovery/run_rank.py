"""Per-rank trainer for the peer-recovery demo.

Runs in three phases:

  Phase 1 — Initial training (DP=2). Both ranks load Qwen 0.5B and train for
            `--warmup-steps`. Rank 0 polls `failure_signal.json` between
            steps; on signal, drops out cleanly to start phase 2.

  Phase 2 — Rank 0 destroys its dist process group and idles, waiting for
            `phase2_port.txt` to appear (the orchestrator writes this once
            it has spawned a fresh, empty rank 1 process). Rank 1 (new
            instance) boots empty and reads the same file.

  Phase 3 — Both ranks call dist.init_process_group with the fresh port,
            forming a brand-new world. Rank 0 broadcasts its model and
            optimizer state to rank 1 — peer-to-peer NCCL, no disk
            involvement. Both ranks then continue training for
            `--cont-steps`.

The rank 0 process is the same Python instance through phases 1+2+3 — it
never gets restarted. Rank 1 is a fresh process for phase 3 (boots empty).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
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
    p.add_argument("--world", type=int, default=2)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--master-port", type=int, required=True,
                   help="Port for phase 1 init_process_group")
    p.add_argument("--phase2-port-file", default=None,
                   help="File where the orchestrator writes the phase-3 port")
    p.add_argument("--signal-path", default=None,
                   help="failure_signal.json (rank 0 polls this)")
    p.add_argument("--warmup-steps", type=int, default=4)
    p.add_argument("--cont-steps", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--is-new-rank1", action="store_true",
                   help="Set on the relaunched rank 1 (skip phase 1)")
    return p.parse_args()


def _check_signal(p: Path | None) -> dict | None:
    if p is None or not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _read_phase2_port(p: Path | None, *, timeout_s: float = 60.0) -> int:
    if p is None:
        raise RuntimeError("phase2-port-file must be supplied")
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if p.exists():
            try:
                return int(p.read_text().strip())
            except Exception:
                pass
        time.sleep(0.1)
    raise RuntimeError(f"timed out waiting for {p}")


def _broadcast_state(model: torch.nn.Module, optimizer, *, src_rank: int,
                      device: str) -> dict[str, int]:
    """Broadcast (model state_dict, optim state_dict) from src_rank.

    Uses `dist.broadcast_object_list` — bulletproof against per-rank
    structural differences (number of buffers, optimizer-state shape, etc.).

    The sender DEEP-COPIES its state_dicts before broadcast. Without the
    deepcopy, `optimizer.state_dict()` shares tensor references with the
    live optimizer, and the broadcast machinery's CPU staging would move
    the sender's actual optimizer state off-GPU, breaking the next
    `optimizer.step()` on the sender.
    """
    import copy

    target = model.module if isinstance(model, DDP) else model
    me = dist.get_rank()
    payload: list = [None]
    bytes_moved = 0
    n_params = 0
    n_optim = 0

    if me == src_rank:
        # Deep-copy: never mutate the live model/optimizer state.
        model_sd = copy.deepcopy(target.state_dict())
        opt_sd = copy.deepcopy(optimizer.state_dict())
        bytes_model = sum(
            v.numel() * v.element_size() for v in model_sd.values()
            if torch.is_tensor(v)
        )
        bytes_opt = sum(
            v.numel() * v.element_size()
            for state in opt_sd.get("state", {}).values()
            for v in state.values() if torch.is_tensor(v)
        )
        n_params = len(model_sd)
        n_optim = sum(
            1 for state in opt_sd.get("state", {}).values()
            for v in state.values() if torch.is_tensor(v)
        )
        bytes_moved = bytes_model + bytes_opt
        payload = [{"model": model_sd, "optim": opt_sd,
                    "bytes_moved": bytes_moved,
                    "n_params": n_params, "n_optim": n_optim}]

    dist.broadcast_object_list(payload, src=src_rank, device=device)

    if me != src_rank:
        bundle = payload[0]
        device_t = torch.device(device)
        # Move all tensors to this rank's local device (the deserialized
        # tensors carry the sender's device, which may differ from ours).
        msd = {k: (v.to(device_t) if torch.is_tensor(v) else v)
               for k, v in bundle["model"].items()}
        target.load_state_dict(msd)
        opt_sd = bundle["optim"]
        for state in opt_sd.get("state", {}).values():
            for k, v in list(state.items()):
                if torch.is_tensor(v):
                    state[k] = v.to(device_t)
        optimizer.load_state_dict(opt_sd)
        bytes_moved = bundle["bytes_moved"]
        n_params = bundle["n_params"]
        n_optim = bundle["n_optim"]

    return {"bytes_moved": int(bytes_moved), "num_params": int(n_params),
            "num_optim_tensors": int(n_optim)}


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pid_dir = out_dir / "pids"
    pid_dir.mkdir(exist_ok=True)
    (pid_dir / f"rank_{args.rank}.pid").write_text(str(os.getpid()))
    events = out_dir / f"rank_{args.rank}.jsonl"
    append_event(events, {"event": "boot", "rank": args.rank,
                           "is_new_rank1": args.is_new_rank1,
                           "pid": os.getpid()})

    rank = args.rank
    world = args.world
    device = cuda_set_device(rank)
    torch.manual_seed(SEED)

    # --- Phase 1: initial training (only the original cohort) ---
    model = optimizer = loader = ddp_model = None
    losses_phase1: list[float] = []

    if not args.is_new_rank1:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(args.master_port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world)
        backend = "nccl" if device.startswith("cuda") else "gloo"
        dist.init_process_group(backend=backend,
                                 timeout=datetime.timedelta(seconds=10))

        model, optimizer, loader, _ = build_model_and_loader(
            device=device, rank=rank, world=world, batch=1, max_len=args.max_len,
        )
        ddp_model = DDP(model, device_ids=[rank] if device.startswith("cuda") else None)
        append_event(events, {"event": "phase1_ready"})

        signal_path = Path(args.signal_path) if args.signal_path else None
        batches = iter(loader)
        for step in range(args.warmup_steps):
            sig = _check_signal(signal_path)
            if sig is not None:
                append_event(events, {"event": "phase1_aborted_by_signal",
                                       "step": step, "signal": sig})
                break
            try:
                batch = next(batches)
            except StopIteration:
                batches = iter(loader)
                batch = next(batches)
            batch = {k: v.to(device) for k, v in batch.items()}
            try:
                t0 = time.time()
                optimizer.zero_grad(set_to_none=True)
                out = ddp_model(**batch)
                loss = out.loss
                loss.backward()
                optimizer.step()
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                losses_phase1.append(float(loss.detach().cpu()))
                append_event(events, {"event": "phase1_step", "step": step,
                                       "loss": losses_phase1[-1],
                                       "wall_s": time.time() - t0})
            except RuntimeError as exc:
                append_event(events, {"event": "phase1_collective_error",
                                       "step": step, "err": repr(exc)[:200]})
                break

    # --- Phase 2: rank 0 idles, rank 1 (new) waits for orchestrator ---
    # Only rank 0 of the original cohort reaches here. Rank 1 was killed.
    if rank == 0 and not args.is_new_rank1:
        try:
            dist.destroy_process_group()
        except Exception:
            pass
        append_event(events, {"event": "phase2_idle_waiting_for_new_rank1"})

    # --- Phase 3: rendezvous + peer transfer + continue ---
    phase2_port = _read_phase2_port(
        Path(args.phase2_port_file) if args.phase2_port_file else None
    )
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(phase2_port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    backend = "nccl" if device.startswith("cuda") else "gloo"
    dist.init_process_group(backend=backend,
                             timeout=datetime.timedelta(seconds=30))
    append_event(events, {"event": "phase3_dist_ready", "port": phase2_port})

    if args.is_new_rank1 or model is None:
        # New rank 1: empty model + optimizer.
        torch.manual_seed(SEED + 99)  # different init to prove the broadcast works
        model, optimizer, loader, _ = build_model_and_loader(
            device=device, rank=rank, world=world, batch=1, max_len=args.max_len,
        )

    # Pre-broadcast checksum: a quick hash of one parameter to prove peer
    # transfer actually changes rank 1's state.
    target = model.module if isinstance(model, DDP) else model
    sample_param = next(target.parameters())
    pre_checksum = float(sample_param.data.float().abs().sum().item())
    append_event(events, {"event": "phase3_pre_broadcast_checksum",
                           "checksum": pre_checksum})

    # Initialize optimizer state on rank 0 if it wasn't yet (no warmup_steps?).
    # In this demo rank 0 has trained, so its optimizer.state is populated.
    if dist.is_initialized():
        torch.cuda.synchronize() if device.startswith("cuda") else None

    t0 = time.time()
    if dist.is_initialized():
        report = _broadcast_state(model, optimizer, src_rank=0, device=device)
        report["wall_s"] = time.time() - t0
        append_event(events, {"event": "peer_transfer_done", **report})

    post_checksum = float(sample_param.data.float().abs().sum().item())
    append_event(events, {"event": "phase3_post_broadcast_checksum",
                           "checksum": post_checksum,
                           "changed": pre_checksum != post_checksum})

    # Re-wrap with DDP against the new pg.
    ddp_model = DDP(model, device_ids=[rank] if device.startswith("cuda") else None)
    append_event(events, {"event": "phase3_ddp_ready"})

    losses_phase3: list[float] = []
    batches = iter(loader)
    for step in range(args.cont_steps):
        try:
            batch = next(batches)
        except StopIteration:
            batches = iter(loader)
            batch = next(batches)
        batch = {k: v.to(device) for k, v in batch.items()}
        try:
            ts = time.time()
            optimizer.zero_grad(set_to_none=True)
            out = ddp_model(**batch)
            loss = out.loss
            loss.backward()
            optimizer.step()
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            losses_phase3.append(float(loss.detach().cpu()))
            append_event(events, {"event": "phase3_step", "step": step,
                                   "loss": losses_phase3[-1],
                                   "wall_s": time.time() - ts})
        except RuntimeError as exc:
            append_event(events, {"event": "phase3_collective_error",
                                   "step": step, "err": repr(exc)[:200]})
            break

    append_event(events, {"event": "exit", "phase1_losses": losses_phase1,
                           "phase3_losses": losses_phase3})
    try:
        dist.destroy_process_group()
    except Exception:
        pass


if __name__ == "__main__":
    main()
