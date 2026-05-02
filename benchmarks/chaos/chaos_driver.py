"""Chaos-driven long training run.

Pattern:
  * Spawn DP=8 cohort training Qwen 1.5B + GSM8K with checkpointing every
    K steps, supervisor + bg watchdog wired (the fluidft inline-recovery
    path from `benchmarks/3way/run_fluidft.py`).
  * Every PERIOD_S seconds, the chaos process picks a random non-zero rank
    and SIGKILLs it.
  * The supervisor catches the kill (~ms), the cohort exits with code 75,
    the orchestrator relaunches all 8 ranks from `ckpt.pt`.
  * REJOIN_S seconds after the kill, the cohort is back online and the
    chaos process resumes its 30s metronome.

Note: Qwen 3B does NOT fit on 24 GB GPUs under pure DDP (fp32 AdamW state
alone is 24.7 GB per rank). To use 3B you'd need FSDP / ZeRO-2 sharding,
which is a non-trivial trainer rewrite. We use Qwen 1.5B here, which has
the same recovery story and fits comfortably (about 9 GB per rank).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = ROOT
THREE_WAY = ROOT / "benchmarks" / "3way"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", default="runs/chaos")
    p.add_argument("--world", type=int, default=8)
    p.add_argument("--total-steps", type=int, default=120)
    p.add_argument("--total-wall-s", type=float, default=600.0,
                   help="Stop after this many seconds even if --total-steps not reached")
    p.add_argument("--period-s", type=float, default=60.0,
                   help="Time between chaos kills")
    p.add_argument("--rejoin-s", type=float, default=0.0,
                   help="Artificial idle window after each kill before the "
                        "orchestrator relaunches. Set to 0 to measure pure "
                        "framework recovery latency.")
    p.add_argument("--ckpt-every", type=int, default=4)
    p.add_argument("--seed", type=int, default=20260501)
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--trainer", choices=["fluidft", "inproc", "session"], default="fluidft",
                   help="fluidft = signal-file path with relaunch; inproc = old "
                        "callback trainer with relaunch; session = FluidSession "
                        "in-process recovery with no cohort relaunch")
    return p.parse_args()


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def wait_for_event(out_dir: Path, world: int, name: str,
                    timeout_s: float = 240.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        ready = 0
        for r in range(world):
            ev = out_dir / f"rank_{r}.jsonl"
            if not ev.exists():
                continue
            try:
                for line in ev.read_text().splitlines():
                    if line and json.loads(line).get("event") == name:
                        ready += 1
                        break
            except Exception:
                pass
        if ready >= world:
            return True
        time.sleep(0.5)
    return False


def cohort_progress(out_dir: Path, world: int) -> tuple[int, list[float]]:
    """Returns (max_step_committed, last_few_losses)."""
    max_step = -1
    losses: list[float] = []
    for r in range(world):
        p = out_dir / f"rank_{r}.jsonl"
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            try:
                e = json.loads(line)
                if e.get("event") == "step_committed":
                    s = int(e.get("step", -1))
                    if s > max_step:
                        max_step = s
                    if r == 0 and "loss" in e:
                        losses.append(float(e["loss"]))
            except Exception:
                pass
    return max_step + 1, losses


def first_post_kill_step_ts(
    out_dir: Path,
    kill_ts: float,
    world: int,
    *,
    min_step: int | None = None,
) -> float | None:
    """Return the timestamp of the first step_committed event on any rank
    that occurs strictly after `kill_ts` and, when provided, after
    `min_step`. None if not found."""
    earliest: float | None = None
    for r in range(world):
        p = out_dir / f"rank_{r}.jsonl"
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            try:
                e = json.loads(line)
                if e.get("event") == "step_committed":
                    step = int(e.get("step", -1))
                    if min_step is not None and step <= min_step:
                        continue
                    ts = float(e.get("ts", 0))
                    if ts > kill_ts and (earliest is None or ts < earliest):
                        earliest = ts
                        break
            except Exception:
                pass
    return earliest


def launch_cohort(out_dir: Path, *, world: int, total_steps: int,
                   master_port: int, signal_path: Path, model: str,
                   ckpt_every: int,
                   trainer: str = "fluidft") -> list[subprocess.Popen]:
    pid_dir = out_dir / "pids"
    pid_dir.mkdir(parents=True, exist_ok=True)
    for f in pid_dir.glob("rank_*.pid"):
        f.unlink()
    if signal_path.exists():
        signal_path.unlink()
    sentinel = out_dir / "training_done"
    if sentinel.exists():
        sentinel.unlink()

    procs: list[subprocess.Popen] = []
    env_base = os.environ.copy()
    env_base.update({
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(master_port),
        "WORLD_SIZE": str(world),
        "FLUIDFT_FAILURE_SIGNAL_PATH": str(signal_path),
        "FLUIDFT_DCP_NO_DIST": "1",
        "FLUIDFT_LIVE_RESHARD": "1",
        "FLUIDFT_INPROCESS_RECOVERY": "1" if trainer == "session" else "0",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
        "TORCH_NCCL_DUMP_ON_TIMEOUT": "0",
        "TORCH_NCCL_ENABLE_MONITORING": "0",
        "TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC": "30",
        "NCCL_TIMEOUT": "30000",
        "TOKENIZERS_PARALLELISM": "false",
        "BENCH_MODEL": model,
    })
    env_base.setdefault("DP_SIZE", "2")
    env_base.setdefault("TP_SIZE", "4")
    for r in range(world):
        env = env_base.copy()
        env["RANK"] = str(r)
        env["LOCAL_RANK"] = str(r)
        if trainer == "session":
            cmd = [sys.executable,
                   str(REPO_ROOT / "benchmarks" / "chaos" / "run_fluidft_inproc.py"),
                   "--steps", str(total_steps),
                   "--out-dir", str(out_dir),
                   "--ckpt-every", str(ckpt_every)]
        elif trainer == "inproc":
            cmd = [sys.executable,
                   str(REPO_ROOT / "benchmarks" / "chaos" / "run_rank_inproc.py"),
                   "--steps", str(total_steps),
                   "--out-dir", str(out_dir),
                   "--ckpt-every", str(ckpt_every)]
        else:
            cmd = [sys.executable, str(THREE_WAY / "run_fluidft.py"),
                   "--steps", str(total_steps),
                   "--out-dir", str(out_dir),
                   "--ckpt-every", str(ckpt_every),
                   "--signal-path", str(signal_path)]
        log_mode = "a" if (out_dir / f"rank_{r}.log").exists() else "w"
        log = (out_dir / f"rank_{r}.log").open(log_mode)
        procs.append(subprocess.Popen(cmd, env=env, stdout=log,
                                       stderr=subprocess.STDOUT))
    return procs


def spawn_supervisor(out_dir: Path, world: int) -> subprocess.Popen:
    cmd = [sys.executable, str(THREE_WAY / "supervisor.py"),
           "--pid-dir", str(out_dir / "pids"),
           "--world", str(world),
           "--signal-path", str(out_dir / "failure_signal.json"),
           "--log", str(out_dir / "supervisor.jsonl")]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)


def kill_rank(pid_dir: Path, victim: int, *, log_path: Path) -> dict:
    pid_file = pid_dir / f"rank_{victim}.pid"
    if not pid_file.exists():
        ev = {"event": "no_pid", "victim": victim, "ts": time.time()}
    else:
        pid = int(pid_file.read_text().strip())
        ev = {"event": "sigkill_sent", "victim": victim, "pid": pid,
              "ts": time.time()}
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            ev["event"] = "process_already_gone"
    with log_path.open("a") as h:
        h.write(json.dumps(ev) + "\n")
    return ev


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_root) / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    pid_dir = out_dir / "pids"
    pid_dir.mkdir(parents=True, exist_ok=True)
    signal_path = out_dir / "failure_signal.json"
    chaos_log = out_dir / "chaos.jsonl"
    rng = random.Random(args.seed)

    print(f"[chaos] out_dir={out_dir}", flush=True)
    print(f"[chaos] model={args.model} world={args.world} "
          f"period={args.period_s}s rejoin={args.rejoin_s}s", flush=True)

    # Phase 1: launch initial cohort + supervisor.
    master_port = free_port()
    procs = launch_cohort(out_dir, world=args.world, total_steps=args.total_steps,
                           master_port=master_port, signal_path=signal_path,
                           model=args.model, ckpt_every=args.ckpt_every,
                           trainer=args.trainer)
    if not wait_for_event(out_dir, args.world, "model_ready", timeout_s=300):
        print("[chaos] timed out waiting for first cohort to load", flush=True)
        for p in procs:
            p.terminate()
        sys.exit(1)
    print(f"[chaos] cohort 1 ready at t={time.time():.1f}", flush=True)
    supervisor = spawn_supervisor(out_dir, args.world)

    bench_start = time.time()
    last_kill_at = bench_start
    cohort_idx = 1
    kill_count = 0

    try:
        while time.time() - bench_start < args.total_wall_s:
            # Check if we've reached total_steps target.
            done_step, _ = cohort_progress(out_dir, args.world)
            if done_step >= args.total_steps:
                print(f"[chaos] reached target {args.total_steps} steps at "
                      f"t={time.time() - bench_start:.1f}s", flush=True)
                break

            # If enough time has passed since last kill, fire one.
            if time.time() - last_kill_at >= args.period_s:
                live_candidates = [
                    r for r, proc in enumerate(procs)
                    if r != 0 and proc.poll() is None
                ]
                if not live_candidates:
                    print("[chaos] no live non-zero ranks left to kill", flush=True)
                    break
                victim = rng.choice(live_candidates)
                cur_step, _ = cohort_progress(out_dir, args.world)
                event = kill_rank(pid_dir, victim, log_path=chaos_log)
                kill_count += 1
                event["step_at_kill"] = cur_step
                event["kill_index"] = kill_count
                event["wall_s"] = time.time() - bench_start
                with chaos_log.open("a") as h:
                    h.write(json.dumps({"event": "chaos_kill_summary",
                                         **event}) + "\n")
                print(f"[chaos] kill #{kill_count} → rank {victim} pid={event.get('pid')} "
                      f"at step {cur_step} t={event['wall_s']:.1f}s", flush=True)

                if args.trainer == "session":
                    first_step_ts = None
                    deadline = time.time() + 90
                    while time.time() < deadline:
                        fs = first_post_kill_step_ts(
                            out_dir,
                            event["ts"],
                            args.world,
                            min_step=event.get("step_at_kill"),
                        )
                        if fs is not None:
                            first_step_ts = fs
                            break
                        time.sleep(0.3)
                    if first_step_ts is not None:
                        latency = first_step_ts - event["ts"]
                        with chaos_log.open("a") as h:
                            h.write(json.dumps({
                                "event": "recovery_latency_observed",
                                "cohort": cohort_idx,
                                "kill_index": kill_count,
                                "kill_ts": event["ts"],
                                "first_post_kill_step_ts": first_step_ts,
                                "latency_s": latency,
                                "mode": "in_process",
                            }) + "\n")
                        print(f"[chaos]   in-process recovery_latency = {latency:.2f}s",
                              flush=True)
                    else:
                        print("[chaos]   no post-kill committed step observed", flush=True)
                    last_kill_at = time.time()
                    continue

                # Wait for the cohort to fully exit before relaunching.
                end_wait = time.time() + 60
                while time.time() < end_wait:
                    if all(p.poll() is not None for p in procs):
                        break
                    time.sleep(0.5)
                for p in procs:
                    try:
                        p.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        p.kill()
                if supervisor.poll() is None:
                    supervisor.terminate()

                # Pause for `rejoin_s` BEFORE relaunching, simulating a
                # GPU coming back online after a controlled drain.
                rejoin_pause = max(0.0, args.rejoin_s - (time.time() - event["ts"]))
                if rejoin_pause > 0:
                    print(f"[chaos] sleeping {rejoin_pause:.1f}s to simulate "
                          f"GPU rejoin window", flush=True)
                    time.sleep(rejoin_pause)

                # Phase: relaunch the cohort. Ranks reload from ckpt.pt.
                cohort_idx += 1
                master_port = free_port()
                procs = launch_cohort(out_dir, world=args.world,
                                        total_steps=args.total_steps,
                                        master_port=master_port,
                                        signal_path=signal_path,
                                        model=args.model,
                                        ckpt_every=args.ckpt_every,
                                        trainer=args.trainer)
                if not wait_for_event(out_dir, args.world, "model_ready",
                                       timeout_s=300):
                    print(f"[chaos] cohort {cohort_idx} failed to come up",
                          flush=True)
                    break
                supervisor = spawn_supervisor(out_dir, args.world)
                with chaos_log.open("a") as h:
                    h.write(json.dumps({"event": "cohort_ready",
                                         "cohort": cohort_idx,
                                         "wall_s": time.time() - bench_start,
                                         "ts": time.time()}) + "\n")
                print(f"[chaos] cohort {cohort_idx} ready at "
                      f"t={time.time() - bench_start:.1f}s", flush=True)
                # Wait for the first post-kill committed step so we can log
                # the true recovery latency (kill_ts → first_step_ts).
                first_step_ts = None
                deadline = time.time() + 90
                while time.time() < deadline:
                    fs = first_post_kill_step_ts(
                        out_dir,
                        event["ts"],
                        args.world,
                        min_step=event.get("step_at_kill"),
                    )
                    if fs is not None:
                        first_step_ts = fs
                        break
                    time.sleep(0.3)
                if first_step_ts is not None:
                    latency = first_step_ts - event["ts"]
                    with chaos_log.open("a") as h:
                        h.write(json.dumps({
                            "event": "recovery_latency_observed",
                            "cohort": cohort_idx,
                            "kill_index": kill_count,
                            "kill_ts": event["ts"],
                            "first_post_kill_step_ts": first_step_ts,
                            "latency_s": latency,
                        }) + "\n")
                    print(f"[chaos]   recovery_latency = {latency:.2f}s "
                          f"(kill #{kill_count} → first post-restart step)",
                          flush=True)
                last_kill_at = time.time()
            time.sleep(2)
    except KeyboardInterrupt:
        print("[chaos] interrupted by user", flush=True)
    finally:
        # Tear everything down.
        for p in procs:
            try:
                p.terminate()
            except Exception:
                pass
        for p in procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
        if supervisor.poll() is None:
            supervisor.terminate()

    final_step, all_losses = cohort_progress(out_dir, args.world)
    summary = {
        "out_dir": str(out_dir),
        "model": args.model,
        "world": args.world,
        "total_steps_target": args.total_steps,
        "final_step_committed": final_step,
        "kill_count": kill_count,
        "cohort_count": cohort_idx,
        "wall_s": time.time() - bench_start,
        "first_loss": all_losses[0] if all_losses else None,
        "last_loss": all_losses[-1] if all_losses else None,
        "all_losses": all_losses,
    }
    (out_dir / "chaos_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[chaos] FINAL: {final_step} steps, {kill_count} kills, "
          f"{cohort_idx} cohorts, {time.time() - bench_start:.1f}s wall, "
          f"loss {summary['first_loss']:.3f} → {summary['last_loss']:.3f}",
          flush=True)


if __name__ == "__main__":
    main()
