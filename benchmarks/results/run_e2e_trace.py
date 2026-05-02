"""End-to-end fault trace bench.

Trace:
  step  0..7   normal training
  step  8      RANK 5 SIGKILL'd
  step  9..15  recovery + continue (or, for naive baseline, full restart)
  step  20     RANK 3 SIGKILL'd
  step  21..27 recovery + continue
  step  32     done

Two policies are compared:
  - fluidft: PID supervisor + bg watchdog + ckpt-restart on exit code 75
  - naive:   no supervisor; survivors block on NCCL collective until the
              C++ watchdog terminates (the 80 s baseline)

Reports cumulative useful steps committed vs wall clock for each policy.
The driver wraps `benchmarks/3way/run_fluidft.py` since that already has
the inline-recovery loop wired.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
THREE_WAY = ROOT / "benchmarks" / "3way"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", default="runs/results/e2e_trace")
    p.add_argument("--world", type=int, default=8)
    p.add_argument("--total-steps", type=int, default=32)
    p.add_argument("--kills", default="8,20",
                   help="Comma-sep step numbers at which to inject a SIGKILL")
    p.add_argument("--policy", choices=["fluidft", "naive"], required=True)
    return p.parse_args()


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]; s.close(); return p


def wait_for_event(out_dir: Path, world: int, name: str, timeout_s: float = 180) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        ready = 0
        for r in range(world):
            ev = out_dir / f"rank_{r}.jsonl"
            if not ev.exists():
                continue
            try:
                for line in ev.read_text().splitlines():
                    if json.loads(line).get("event") == name:
                        ready += 1; break
            except Exception:
                pass
        if ready >= world:
            return True
        time.sleep(0.5)
    return False


def cohort_completed_steps(out_dir: Path, world: int) -> int:
    max_step = -1
    for r in range(world):
        p = out_dir / f"rank_{r}.jsonl"
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            try:
                e = json.loads(line)
                if e.get("event") == "step_committed":
                    max_step = max(max_step, int(e.get("step", -1)))
            except Exception:
                pass
    return max_step + 1


def launch_fluidft_cohort(out_dir: Path, *, world: int, steps: int, mode: str,
                           master_port: int, signal_path: Path) -> list[subprocess.Popen]:
    pid_dir = out_dir / "pids"
    pid_dir.mkdir(parents=True, exist_ok=True)
    for f in pid_dir.glob("rank_*.pid"):
        f.unlink()
    if signal_path.exists():
        signal_path.unlink()
    sentinel = out_dir / "training_done"
    if sentinel.exists():
        sentinel.unlink()

    procs = []
    env_base = os.environ.copy()
    env_base["MASTER_ADDR"] = "127.0.0.1"
    env_base["MASTER_PORT"] = str(master_port)
    env_base["WORLD_SIZE"] = str(world)
    env_base["FLUIDFT_DCP_NO_DIST"] = "1"
    env_base["FLUIDFT_LIVE_RESHARD"] = "1"
    env_base["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
    env_base["TORCH_NCCL_DUMP_ON_TIMEOUT"] = "0" if mode == "fluidft" else "1"
    env_base["TORCH_NCCL_ENABLE_MONITORING"] = "0" if mode == "fluidft" else "1"
    env_base["NCCL_TIMEOUT"] = "5000" if mode == "fluidft" else "20000"
    env_base["NCCL_P2P_DISABLE"] = "1"
    env_base["NCCL_IB_DISABLE"] = "1"
    env_base["NCCL_SHM_DISABLE"] = "1"

    for r in range(world):
        env = env_base.copy()
        env["RANK"] = str(r); env["LOCAL_RANK"] = str(r)
        cmd = [sys.executable, str(THREE_WAY / "run_fluidft.py"),
               "--steps", str(steps), "--out-dir", str(out_dir)]
        if mode == "fluidft":
            cmd.extend(["--signal-path", str(signal_path)])
        log_mode = "a" if (out_dir / f"rank_{r}.log").exists() else "w"
        log = (out_dir / f"rank_{r}.log").open(log_mode)
        procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
    return procs


def spawn_supervisor(out_dir: Path, world: int) -> subprocess.Popen:
    cmd = [sys.executable, str(THREE_WAY / "supervisor.py"),
           "--pid-dir", str(out_dir / "pids"),
           "--world", str(world),
           "--signal-path", str(out_dir / "failure_signal.json"),
           "--log", str(out_dir / "supervisor.jsonl")]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def kill_at_step(out_dir: Path, world: int, *, target_step: int,
                  victim: int, log_path: Path) -> dict:
    """Wait for the cohort to commit `target_step`, then SIGKILL the victim."""
    pid_dir = out_dir / "pids"
    deadline = time.time() + 600
    while time.time() < deadline:
        if cohort_completed_steps(out_dir, world) > target_step:
            break
        time.sleep(0.2)
    pid_file = pid_dir / f"rank_{victim}.pid"
    if not pid_file.exists():
        return {"event": "no_pid_file_at_kill", "victim": victim, "ts": time.time()}
    pid = int(pid_file.read_text().strip())
    ev = {"event": "sigkill_sent", "victim": victim, "pid": pid,
          "step": target_step, "ts": time.time()}
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        ev["event"] = "process_already_gone"
    with log_path.open("a") as h:
        h.write(json.dumps(ev) + "\n")
    return ev


def run_trace(out_dir: Path, *, world: int, total_steps: int,
              kill_steps: list[int], mode: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    master_port = free_port()
    signal_path = out_dir / "failure_signal.json"
    kill_log = out_dir / "kills.jsonl"

    t_start = time.time()
    procs = launch_fluidft_cohort(out_dir, world=world, steps=total_steps,
                                    mode=mode, master_port=master_port,
                                    signal_path=signal_path)
    wait_for_event(out_dir, world, "model_ready", timeout_s=180)
    sup = spawn_supervisor(out_dir, world) if mode == "fluidft" else None

    cohorts_run = 1
    kill_idx = 0
    sorted_kills = sorted(kill_steps)
    rotation = [5, 3, 2, 7, 1]  # victims for sequential kills

    while time.time() - t_start < 480 and kill_idx < len(sorted_kills):
        kill_at = sorted_kills[kill_idx]
        victim = rotation[kill_idx % len(rotation)]
        kill_at_step(out_dir, world, target_step=kill_at,
                     victim=victim, log_path=kill_log)
        kill_idx += 1
        # Wait for cohort to exit (either via supervisor for fluidft, or NCCL
        # watchdog for naive).
        wait_deadline = time.time() + (60 if mode == "fluidft" else 300)
        while time.time() < wait_deadline:
            alive = sum(1 for p in procs if p.poll() is None)
            if alive == 0:
                break
            time.sleep(0.5)
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
        if sup is not None and sup.poll() is None:
            sup.terminate()

        if cohort_completed_steps(out_dir, world) >= total_steps:
            break

        # Relaunch — both fluidft and naive eventually need ckpt-restart.
        cohorts_run += 1
        master_port = free_port()
        with (out_dir / "orchestrator.jsonl").open("a") as h:
            h.write(json.dumps({"event": "relaunch", "cohort": cohorts_run,
                                 "ts": time.time()}) + "\n")
        procs = launch_fluidft_cohort(out_dir, world=world, steps=total_steps,
                                        mode=mode, master_port=master_port,
                                        signal_path=signal_path)
        wait_for_event(out_dir, world, "model_ready", timeout_s=180)
        if mode == "fluidft":
            sup = spawn_supervisor(out_dir, world)

    # Wait for the final cohort to either finish or time out.
    wait_deadline = time.time() + 300
    while time.time() < wait_deadline:
        alive = sum(1 for p in procs if p.poll() is None)
        if alive == 0:
            break
        time.sleep(0.5)
    for p in procs:
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
    if sup is not None and sup.poll() is None:
        sup.terminate()

    final_step = cohort_completed_steps(out_dir, world)
    return {
        "mode": mode,
        "world": world,
        "total_steps_target": total_steps,
        "final_step_committed": final_step,
        "cohorts_run": cohorts_run,
        "kill_steps": sorted_kills,
        "wall_s": time.time() - t_start,
    }


def main() -> None:
    args = parse_args()
    kill_steps = [int(x) for x in args.kills.split(",")]
    out_dir = Path(args.out_root) / time.strftime("%Y%m%d_%H%M%S") / args.policy
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_trace(out_dir, world=args.world, total_steps=args.total_steps,
                     kill_steps=kill_steps, mode=args.policy)
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
