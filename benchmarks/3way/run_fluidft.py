"""FluidFT trainer with inline recovery wired (Qwen 7B + GSM8K, DP=2 x TP=4).

Detection is supervisor-driven (matches NVRx's elastic-agent model): a separate
process polls PIDs at 300ms and writes `failure_signal.json` when any rank
dies. The training loop polls this file inside `sess.boundary` between steps
— much faster than waiting on NCCL's 80s watchdog cycle.

On detection:
  1. Call `sess.recover(events)` → planner picks a target layout (for DP=8
     with no spare and no TP, this is `drop_structural_unit` or
     `restore_checkpoint` depending on policy).
  2. Save the latest local state to `ckpt.pt`.
  3. Exit with code 75 — the orchestrator's outer launcher restarts the
     remaining ranks (or all of them, drop-replica style) from the
     checkpoint. This is the only path stock PyTorch supports without
     deeper NCCL surgery.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    SEED,
    RunResult,
    append_event,
    build_2d_mesh,
    build_model_and_loader,
    cuda_set_device,
    dp_allreduce_grads,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--ckpt-every", type=int, default=4)
    p.add_argument("--signal-path", default=None,
                   help="Path to failure_signal.json written by the supervisor")
    return p.parse_args()


def _check_failure_signal(path: Path | None) -> dict | None:
    if path is None or not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _start_signal_watchdog_thread(
    signal_path: Path | None,
    *,
    rank: int,
    out_dir: Path,
    poll_s: float = 0.2,
) -> threading.Event:
    """Background watchdog: force-exit on supervisor signal.

    Polls the supervisor's failure_signal.json at ~200 ms. If the signal
    appears AND the main thread isn't yet at a clean shutdown, calls
    `os._exit(75)`. This bypasses NCCL's collective+watchdog combined wait
    (which can block the main thread for 25–80 seconds).

    Returns a `threading.Event` the main thread can `set()` to suppress the
    auto-exit (e.g. once it's already started a graceful save+exit).
    """
    suppressed = threading.Event()

    def _watch() -> None:
        while not suppressed.is_set():
            sig = _check_failure_signal(signal_path)
            if sig is not None and not suppressed.is_set():
                # Append a marker the main thread can read on restart.
                marker = out_dir / f"rank_{rank}_force_exit.jsonl"
                try:
                    with marker.open("a") as h:
                        h.write(json.dumps({
                            "event": "watchdog_force_exit",
                            "ts": time.time(),
                            "signal": sig,
                        }) + "\n")
                except Exception:
                    pass
                # Hard exit so we don't get stuck in NCCL.
                os._exit(75)
            time.sleep(poll_s)

    t = threading.Thread(target=_watch, daemon=True)
    t.start()
    return suppressed


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    pid_dir = out_dir / "pids"
    pid_dir.mkdir(parents=True, exist_ok=True)

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    (pid_dir / f"rank_{rank}.pid").write_text(str(os.getpid()))
    events = out_dir / f"rank_{rank}.jsonl"
    signal_path = Path(args.signal_path) if args.signal_path else None
    append_event(events, {"event": "boot", "rank": rank, "world": world,
                           "pid": os.getpid()})

    device = cuda_set_device(local_rank)
    torch.manual_seed(SEED)
    backend = "nccl" if device.startswith("cuda") else "gloo"
    # Short PG timeout so collective failures surface fast if the supervisor
    # path is missed for any reason.
    dist.init_process_group(backend=backend, timeout=datetime.timedelta(seconds=5))

    import fluidft as fluid

    policy = fluid.RecoveryPolicy(
        allow=[fluid.Allow.RebalanceWork, fluid.Allow.DropStructuralUnit,
               fluid.Allow.RestoreCheckpoint],
    )

    mesh_info = build_2d_mesh(device=device, world=world, rank=rank)
    append_event(events, {"event": "mesh_ready", "dp_size": mesh_info.dp_size,
                           "tp_size": mesh_info.tp_size,
                           "dp_rank": mesh_info.dp_rank,
                           "tp_rank": mesh_info.tp_rank})
    model, optimizer, loader, tokenizer = build_model_and_loader(
        device=device, rank=rank, world=world, mesh_info=mesh_info,
    )
    base_model = model
    append_event(events, {"event": "model_ready"})

    # Background failure-watchdog thread: bypasses NCCL's 25–80s collective
    # timeout by force-exiting on supervisor signal. NVRx-equivalent timing.
    watchdog_suppressed = _start_signal_watchdog_thread(
        signal_path, rank=rank, out_dir=out_dir,
    )

    sess = fluid.session(policy=policy, backend="pytorch", job_name="bench3way_fluidft")
    sess.__enter__()

    ckpt_path = out_dir / "ckpt.pt"
    step_path = out_dir / "ckpt_step.json"
    start_step = 0
    if step_path.exists():
        try:
            start_step = int(json.loads(step_path.read_text()).get("step", 0))
            append_event(events, {"event": "resumed_from_step_marker",
                                   "step": start_step})
        except Exception as exc:
            append_event(events, {"event": "ckpt_load_failed", "err": repr(exc)})
    elif ckpt_path.exists() and mesh_info.tp_size == 1:
        try:
            sd = torch.load(ckpt_path, map_location=device)
            base_model.load_state_dict(sd["model"])
            optimizer.load_state_dict(sd["optim"])
            start_step = int(sd.get("step", 0))
            append_event(events, {"event": "resumed_from_ckpt", "step": start_step})
        except Exception as exc:
            append_event(events, {"event": "ckpt_load_failed", "err": repr(exc)})

    result = RunResult(framework="fluidft", target_steps=args.steps)
    losses: list[float] = []
    t_start = time.time()
    pre_fault_step = None
    recovery_t0 = None
    survived = False
    batches = iter(loader)

    exit_for_restart = False
    try:
        for step in range(start_step, args.steps):
            with sess.boundary("train_step", step=step):
                # ---- 1. Supervisor-driven detection (fast path) -----------
                signal = _check_failure_signal(signal_path)
                if signal is not None:
                    append_event(events, {"event": "supervisor_signal", "step": step,
                                           "signal": signal})
                    if pre_fault_step is None:
                        pre_fault_step = step - 1
                        recovery_t0 = time.time()
                    # Invoke planner (records the chosen action in events).
                    try:
                        dead_rank = int(signal.get("rank", -1))
                        decision = sess.recover(
                            fluid.ResourceEvent.loss(str(dead_rank)),
                            execute=False,
                        )
                        append_event(events, {
                            "event": "fluidft_recovery_decision",
                            "ok": decision.ok,
                            "action": getattr(decision.plan, "action", None),
                            "explanation": getattr(decision.plan, "explanation", None),
                        })
                    except Exception as exc:
                        append_event(events, {"event": "recover_call_failed",
                                               "err": repr(exc)})
                    if rank == 0:
                        try:
                            step_path.write_text(json.dumps({"step": step,
                                                              "ts": time.time()}))
                            append_event(events, {"event": "step_marker_saved",
                                                   "step": step})
                            if mesh_info.tp_size == 1:
                                tmp = ckpt_path.with_suffix(".tmp")
                                torch.save({"model": base_model.state_dict(),
                                            "optim": optimizer.state_dict(),
                                            "step": step}, tmp)
                                tmp.replace(ckpt_path)
                                append_event(events, {"event": "ckpt_saved_on_failure",
                                                       "step": step})
                        except Exception as exc:
                            append_event(events, {"event": "ckpt_save_failed",
                                                   "err": repr(exc)})
                    exit_for_restart = True
                    watchdog_suppressed.set()
                    break

                # ---- 2. Train step --------------------------------------
                try:
                    batch = next(batches)
                except StopIteration:
                    batches = iter(loader)
                    batch = next(batches)
                batch = {k: v.to(device) for k, v in batch.items()}
                try:
                    t_step = time.time()
                    optimizer.zero_grad(set_to_none=True)
                    out = model(**batch)
                    loss = out.loss
                    loss.backward()
                    dp_allreduce_grads(model, mesh_info.dp_group)
                    optimizer.step()
                    if device.startswith("cuda"):
                        torch.cuda.synchronize()
                    losses.append(float(loss.detach().cpu()))
                    append_event(events, {"event": "step_committed", "step": step,
                                           "loss": losses[-1],
                                           "wall_s": time.time() - t_step})
                except RuntimeError as exc:
                    msg = repr(exc)
                    append_event(events, {"event": "collective_error", "step": step,
                                           "err": msg[:200]})
                    if pre_fault_step is None:
                        pre_fault_step = step - 1
                        recovery_t0 = time.time()
                    exit_for_restart = True
                    watchdog_suppressed.set()
                    break

                # ---- 3. Periodic checkpoint -----------------------------
                if (step + 1) % args.ckpt_every == 0 and rank == 0:
                    try:
                        step_path.write_text(json.dumps({"step": step + 1,
                                                          "ts": time.time()}))
                        if mesh_info.tp_size == 1:
                            tmp = ckpt_path.with_suffix(".tmp")
                            torch.save({"model": base_model.state_dict(),
                                        "optim": optimizer.state_dict(),
                                        "step": step + 1}, tmp)
                            tmp.replace(ckpt_path)
                        append_event(events, {"event": "ckpt_saved", "step": step + 1})
                    except Exception as exc:
                        append_event(events, {"event": "ckpt_save_failed",
                                               "err": repr(exc)})
        else:
            survived = True
        result.completed_steps = start_step + len(losses)
    except Exception as exc:
        append_event(events, {"event": "exception", "err": repr(exc)})
        result.error = repr(exc)
    finally:
        try:
            sess.__exit__(None, None, None)
        except Exception:
            pass
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass
        result.wall_s = time.time() - t_start
        result.losses = losses
        result.survived_kill = survived
        if losses:
            result.initial_loss = losses[0]
            result.final_loss = losses[-1]
        if pre_fault_step is not None:
            result.pre_fault_step = pre_fault_step
            if recovery_t0 is not None:
                result.recovery_latency_s = time.time() - recovery_t0
        # Suppress the watchdog before clean exit so the supervisor doesn't
        # interpret a normal end-of-training process exit as a fault.
        watchdog_suppressed.set()
        result.write(out_dir / f"rank_{rank}_summary.json")
        append_event(events, {"event": "exit", "completed_steps": result.completed_steps,
                               "survived": survived,
                               "exit_for_restart": exit_for_restart})
        if rank == 0 and not exit_for_restart and survived:
            # Drop a sentinel that tells the supervisor to stop polling.
            (out_dir / "training_done").write_text(
                json.dumps({"ts": time.time(), "completed_steps": result.completed_steps})
            )
        if exit_for_restart:
            sys.exit(75)


if __name__ == "__main__":
    main()
