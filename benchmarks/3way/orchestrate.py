"""Orchestrate the 3-way fluidft / torchft / nvrx comparison.

Realistic failure model:
  * For each framework, launch the worker processes.
  * Spawn an *external* killer with a randomized delay (10s..20s after the
    workers are running). The killer picks one rank uniformly and SIGKILLs
    it. The training scripts have NO knowledge of this kill.
  * Wait for the run to complete (or timeout) and aggregate metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", default="runs/bench_3way")
    p.add_argument("--world", type=int, default=8)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--frameworks", default="fluidft,torchft,nvrx",
                   help="Comma-sep subset")
    # The kill timer starts only AFTER all PID files appear (model loaded +
    # boot events written). Inside the running window, the kill happens at a
    # random offset chosen by the killer.
    p.add_argument("--kill-after-min-s", type=float, default=20.0)
    p.add_argument("--kill-after-max-s", type=float, default=40.0)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--timeout-s", type=float, default=240.0)
    return p.parse_args()


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def wait_for_event(out_dir: Path, world: int, event_name: str, *, timeout_s: float = 120.0) -> bool:
    """Block until every rank has logged at least one `event_name`."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        ready = 0
        for r in range(world):
            ev_path = out_dir / f"rank_{r}.jsonl"
            if not ev_path.exists():
                continue
            try:
                for line in ev_path.read_text().splitlines():
                    obj = json.loads(line)
                    if obj.get("event") == event_name:
                        ready += 1
                        break
            except Exception:
                pass
        if ready >= world:
            return True
        time.sleep(0.5)
    return False


def spawn_external_killer(*, world: int, pid_dir: Path, log_path: Path,
                          kill_min_s: float, kill_max_s: float, seed: int,
                          exclude_ranks: list[int]) -> subprocess.Popen:
    cmd = [
        sys.executable, str(HERE / "external_killer.py"),
        "--pid-dir", str(pid_dir),
        "--world", str(world),
        "--exclude", ",".join(str(r) for r in exclude_ranks),
        "--kill-after-min-s", str(kill_min_s),
        "--kill-after-max-s", str(kill_max_s),
        "--seed", str(seed),
        "--log", str(log_path),
    ]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run_torchft(out_dir: Path, *, world: int, steps: int, kill_after: tuple[float, float],
                seed: int, timeout_s: float) -> dict:
    """Each rank is a separate torchft replica with min_replica_size=world-1."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pid_dir = out_dir / "pids"
    pid_dir.mkdir(exist_ok=True)
    lh_port = free_port()
    lh_log = out_dir / "lighthouse.log"

    # Start the lighthouse (torchft's coordinator).
    lh_proc = subprocess.Popen(
        ["torchft_lighthouse", "--bind", f"0.0.0.0:{lh_port}",
         "--min_replicas", str(max(1, world - 1)), "--quorum_tick_ms", "100",
         "--join_timeout_ms", "20000"],
        stdout=lh_log.open("w"), stderr=subprocess.STDOUT,
    )
    time.sleep(2.0)

    procs: list[subprocess.Popen] = []
    env_base = os.environ.copy()
    env_base["TORCHFT_LIGHTHOUSE"] = f"http://127.0.0.1:{lh_port}"
    env_base["TORCHFT_QUORUM_TIMEOUT"] = "20"
    env_base["MASTER_ADDR"] = "127.0.0.1"
    env_base["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
    env_base["NCCL_TIMEOUT"] = "30000"
    # TorchFT is single-axis (DP=8) by design: each rank is its own replica
    # with internal world_size=1. Composing TFTDDP with HF tp_plan would
    # require non-trivial torchft surgery; we leave it native for the
    # comparison and document the limitation in the results.
    # Each torchft replica's Manager opens its own internal store; give it a
    # unique store port to avoid collisions on a single host.
    for r in range(world):
        env = env_base.copy()
        env["MASTER_PORT"] = str(30000 + r)
        env["CUDA_VISIBLE_DEVICES"] = str(r)
        cmd = [sys.executable, str(HERE / "run_torchft.py"),
               "--rank", str(r), "--world", str(world), "--steps", str(steps),
               "--out-dir", str(out_dir),
               "--lighthouse", f"http://127.0.0.1:{lh_port}"]
        log = (out_dir / f"rank_{r}.log").open("w")
        procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))

    # Wait for PID files to appear before launching the killer.
    # Wait until every rank has loaded the Qwen model and entered the
    # training loop — kills before that point hang the surviving ranks in
    # NCCL init rather than mid-training, which is not what we want to
    # measure.
    wait_for_event(out_dir, world, "model_ready", timeout_s=180)

    killer = spawn_external_killer(world=world, pid_dir=pid_dir,
                                   log_path=out_dir / "killer.jsonl",
                                   kill_min_s=kill_after[0], kill_max_s=kill_after[1],
                                   seed=seed, exclude_ranks=[])

    end = time.time() + timeout_s
    for p in procs:
        try:
            p.wait(timeout=max(1, end - time.time()))
        except subprocess.TimeoutExpired:
            p.kill()
    killer.wait()
    lh_proc.terminate()
    try:
        lh_proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        lh_proc.kill()

    return summarize_results(out_dir, world=world, framework="torchft")


def _launch_fluidft_cohort(*, out_dir: Path, world: int, steps: int,
                            signal_path: Path, master_port: int) -> list[subprocess.Popen]:
    pid_dir = out_dir / "pids"
    pid_dir.mkdir(parents=True, exist_ok=True)
    # Clear stale PID files so the supervisor sees only the live cohort.
    for f in pid_dir.glob("rank_*.pid"):
        f.unlink()
    if signal_path.exists():
        signal_path.unlink()
    sentinel = out_dir / "training_done"
    if sentinel.exists():
        sentinel.unlink()

    procs: list[subprocess.Popen] = []
    env_base = os.environ.copy()
    env_base["MASTER_ADDR"] = "127.0.0.1"
    env_base["MASTER_PORT"] = str(master_port)
    env_base["WORLD_SIZE"] = str(world)
    env_base["FLUIDFT_DCP_NO_DIST"] = "1"
    env_base["FLUIDFT_LIVE_RESHARD"] = "1"
    # 2-D mesh: DP=2 x TP=4 on 8 H200s. Override via env if caller set them.
    env_base.setdefault("DP_SIZE", "2")
    env_base.setdefault("TP_SIZE", "4")
    env_base["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
    # Skip the 60s flight-recorder dump cycle and the heartbeat watchdog
    # (which adds ~22s of "watchdog got stuck" before terminating).
    env_base["TORCH_NCCL_DUMP_ON_TIMEOUT"] = "0"
    env_base["TORCH_NCCL_ENABLE_MONITORING"] = "0"
    env_base["TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC"] = "30"
    env_base["NCCL_TIMEOUT"] = "30000"
    for r in range(world):
        env = env_base.copy()
        env["RANK"] = str(r)
        env["LOCAL_RANK"] = str(r)
        cmd = [sys.executable, str(HERE / "run_fluidft.py"),
               "--steps", str(steps), "--out-dir", str(out_dir),
               "--signal-path", str(signal_path)]
        log_mode = "a" if (out_dir / f"rank_{r}.log").exists() else "w"
        log = (out_dir / f"rank_{r}.log").open(log_mode)
        procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
    return procs


def _spawn_supervisor(*, pid_dir: Path, world: int, signal_path: Path,
                      log_path: Path) -> subprocess.Popen:
    cmd = [sys.executable, str(HERE / "supervisor.py"),
           "--pid-dir", str(pid_dir),
           "--world", str(world),
           "--signal-path", str(signal_path),
           "--log", str(log_path)]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run_fluidft(out_dir: Path, *, world: int, steps: int, kill_after: tuple[float, float],
                seed: int, timeout_s: float, max_restarts: int = 2) -> dict:
    """fluidft path: supervisor-driven detection + planner-driven recovery
    + checkpoint-restart on exit code 75 (matches NVRx's restart cadence)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pid_dir = out_dir / "pids"
    pid_dir.mkdir(exist_ok=True)
    master_port = free_port()
    signal_path = out_dir / "failure_signal.json"

    # Phase 1: launch initial cohort + supervisor + external killer.
    procs = _launch_fluidft_cohort(out_dir=out_dir, world=world, steps=steps,
                                    signal_path=signal_path, master_port=master_port)
    wait_for_event(out_dir, world, "model_ready", timeout_s=180)

    supervisor = _spawn_supervisor(pid_dir=pid_dir, world=world,
                                   signal_path=signal_path,
                                   log_path=out_dir / "supervisor.jsonl")
    killer = spawn_external_killer(world=world, pid_dir=pid_dir,
                                   log_path=out_dir / "killer.jsonl",
                                   kill_min_s=kill_after[0], kill_max_s=kill_after[1],
                                   seed=seed, exclude_ranks=[0])

    end = time.time() + timeout_s
    for p in procs:
        try:
            p.wait(timeout=max(1, end - time.time()))
        except subprocess.TimeoutExpired:
            p.kill()

    # Phase 2: if any rank exited with 75 (restart_required), relaunch from ckpt.
    restart_count = 0
    while restart_count < max_restarts:
        codes = [p.returncode for p in procs]
        wants_restart = any(c == 75 for c in codes)
        if not wants_restart:
            break
        restart_count += 1
        with (out_dir / "orchestrator.jsonl").open("a") as h:
            h.write(json.dumps({"event": "fluidft_restart", "round": restart_count,
                                 "exit_codes": codes, "ts": time.time()}) + "\n")

        # Relaunch with the same world; ranks load ckpt from disk.
        master_port = free_port()
        if signal_path.exists():
            signal_path.unlink()
        procs = _launch_fluidft_cohort(out_dir=out_dir, world=world, steps=steps,
                                        signal_path=signal_path, master_port=master_port)
        wait_for_event(out_dir, world, "model_ready", timeout_s=180)
        # Re-spawn supervisor on the new PID set.
        try:
            if supervisor.poll() is None:
                supervisor.terminate()
        except Exception:
            pass
        supervisor = _spawn_supervisor(pid_dir=pid_dir, world=world,
                                       signal_path=signal_path,
                                       log_path=out_dir / "supervisor.jsonl")
        end = time.time() + timeout_s
        for p in procs:
            try:
                p.wait(timeout=max(1, end - time.time()))
            except subprocess.TimeoutExpired:
                p.kill()

    try:
        if supervisor.poll() is None:
            supervisor.terminate()
    except Exception:
        pass
    killer.wait()
    return summarize_results(out_dir, world=world, framework="fluidft")


def run_nvrx(out_dir: Path, *, world: int, steps: int, kill_after: tuple[float, float],
             seed: int, timeout_s: float) -> dict:
    """Use NVRx ft_launcher; max-restarts=2 lets it resume from checkpoint."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pid_dir = out_dir / "pids"
    pid_dir.mkdir(exist_ok=True)

    cmd = [
        "ft_launcher",
        "--standalone",
        f"--nproc-per-node={world}",
        "--max-restarts=2",
        "--ft-restart-policy=any-failed",
        "--rdzv-conf", "use_infra_group_rank=false",
        str(HERE / "run_nvrx.py"),
        "--steps", str(steps),
        "--out-dir", str(out_dir),
        "--ckpt-every", "4",
    ]
    env = os.environ.copy()
    env["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
    env["NCCL_TIMEOUT"] = "30000"
    env["GROUP_RANK"] = "0"  # ft_launcher's use_infra_group_rank fallback
    env.setdefault("DP_SIZE", "2")
    env.setdefault("TP_SIZE", "4")
    proc_log = (out_dir / "ft_launcher.log").open("w")
    proc = subprocess.Popen(cmd, env=env, stdout=proc_log, stderr=subprocess.STDOUT)

    # Wait for PID files
    # Wait until every rank has loaded the Qwen model and entered the
    # training loop — kills before that point hang the surviving ranks in
    # NCCL init rather than mid-training, which is not what we want to
    # measure.
    wait_for_event(out_dir, world, "model_ready", timeout_s=180)

    killer = spawn_external_killer(world=world, pid_dir=pid_dir,
                                   log_path=out_dir / "killer.jsonl",
                                   kill_min_s=kill_after[0], kill_max_s=kill_after[1],
                                   seed=seed, exclude_ranks=[0])
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
    killer.wait()
    return summarize_results(out_dir, world=world, framework="nvrx")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out: list[dict] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def summarize_results(out_dir: Path, *, world: int, framework: str) -> dict:
    """Aggregate from rank_*.jsonl event logs (written incrementally).

    Per-rank summary files often don't exist because NCCL's C++ watchdog
    terminates the process before Python's `finally` runs. Event logs
    survive because each step appends one line that's flushed.
    """
    killer_log = out_dir / "killer.jsonl"
    kill_event = None
    for ev in _read_jsonl(killer_log):
        if ev.get("event") == "sigkill_sent":
            kill_event = ev

    per_rank: list[dict] = []
    for r in range(world):
        events = _read_jsonl(out_dir / f"rank_{r}.jsonl")
        steps_committed = [e for e in events if e.get("event") == "step_committed"]
        boot = next((e for e in events if e.get("event") == "boot"), None)
        model_ready = next((e for e in events if e.get("event") == "model_ready"), None)
        last_step = max((int(e.get("step", -1)) for e in steps_committed), default=-1)
        losses = [float(e["loss"]) for e in steps_committed if "loss" in e]
        had_collective_error = any(e.get("event") == "collective_error" for e in events)
        had_resume = any(e.get("event") == "resumed_from_ckpt" for e in events)
        per_rank.append({
            "rank": r,
            "boot_ts": boot.get("ts") if boot else None,
            "model_ready_ts": model_ready.get("ts") if model_ready else None,
            "completed_steps": last_step + 1,
            "losses": losses,
            "had_collective_error": had_collective_error,
            "had_resume_from_ckpt": had_resume,
            "events_count": len(events),
        })

    completed = [p["completed_steps"] for p in per_rank]
    progressed = [p for p in per_rank if p["completed_steps"] > 0]

    # Steps before kill: max step committed before kill_event timestamp.
    kill_ts = kill_event["ts"] if kill_event else None
    pre_kill_step = None
    post_kill_step = None
    if kill_ts is not None:
        for r in range(world):
            events = _read_jsonl(out_dir / f"rank_{r}.jsonl")
            for e in events:
                if e.get("event") == "step_committed":
                    if e["ts"] <= kill_ts:
                        pre_kill_step = max(pre_kill_step or -1, int(e["step"]))
                    else:
                        post_kill_step = max(post_kill_step or -1, int(e["step"]))

    # Recovery latency: time from kill to first step_committed AFTER kill on
    # any surviving rank (excluding the victim).
    recovery_latency = None
    if kill_ts is not None and kill_event:
        victim = int(kill_event.get("victim", -1))
        first_post_kill_ts = None
        for r in range(world):
            if r == victim:
                continue
            events = _read_jsonl(out_dir / f"rank_{r}.jsonl")
            for e in events:
                if e.get("event") == "step_committed" and e["ts"] > kill_ts:
                    if first_post_kill_ts is None or e["ts"] < first_post_kill_ts:
                        first_post_kill_ts = e["ts"]
                    break
        if first_post_kill_ts is not None:
            recovery_latency = first_post_kill_ts - kill_ts

    # Loss progression: union over ranks (for fixed step indices).
    losses_aggregate = []
    max_steps = max(completed) if completed else 0
    for step in range(max_steps):
        vals = []
        for p in progressed:
            if step < len(p["losses"]):
                vals.append(p["losses"][step])
        if vals:
            losses_aggregate.append(sum(vals) / len(vals))

    # Survived kill = ranks that committed at least one step AFTER kill_ts.
    survived = 0
    if kill_ts is not None and kill_event:
        victim = int(kill_event.get("victim", -1))
        for r in range(world):
            if r == victim:
                continue
            events = _read_jsonl(out_dir / f"rank_{r}.jsonl")
            if any(e.get("event") == "step_committed" and e["ts"] > kill_ts for e in events):
                survived += 1

    return {
        "framework": framework,
        "world": world,
        "ranks_progressed": len(progressed),
        "ranks_completed_steps": completed,
        "max_completed_steps": max(completed) if completed else 0,
        "min_completed_steps": min(completed) if completed else 0,
        "ranks_survived_kill": survived,
        "kill_event": kill_event,
        "pre_kill_step": pre_kill_step,
        "post_kill_step": post_kill_step,
        "recovery_latency_s": recovery_latency,
        "losses_aggregate": losses_aggregate,
        "initial_loss": losses_aggregate[0] if losses_aggregate else None,
        "final_loss": losses_aggregate[-1] if losses_aggregate else None,
        "ranks_resumed_from_ckpt": sum(1 for p in per_rank if p["had_resume_from_ckpt"]),
        "ranks_with_collective_error": sum(1 for p in per_rank if p["had_collective_error"]),
    }


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    out_root = Path(args.out_root) / time.strftime("%Y%m%d_%H%M%S")
    out_root.mkdir(parents=True, exist_ok=True)

    runners = {"fluidft": run_fluidft, "torchft": run_torchft, "nvrx": run_nvrx}
    selected = [f.strip() for f in args.frameworks.split(",") if f.strip()]
    aggregate = {"args": vars(args), "results": {}}

    for fw in selected:
        if fw not in runners:
            print(f"unknown framework: {fw}", file=sys.stderr)
            continue
        seed = rng.randint(1, 2**31 - 1)
        out_dir = out_root / fw
        print(f"\n=== running {fw} (seed={seed}) ===", flush=True)
        try:
            res = runners[fw](
                out_dir,
                world=args.world,
                steps=args.steps,
                kill_after=(args.kill_after_min_s, args.kill_after_max_s),
                seed=seed,
                timeout_s=args.timeout_s,
            )
        except Exception as exc:  # noqa: BLE001
            res = {"framework": fw, "error": repr(exc)}
        aggregate["results"][fw] = res
        print(f"  {fw}: ranks_surviving={res.get('ranks_surviving')}, "
              f"max_steps={res.get('max_completed_steps')}, "
              f"min_steps={res.get('min_completed_steps')}, "
              f"final_loss={res.get('final_loss')}", flush=True)

    out_path = out_root / "comparison.json"
    out_path.write_text(json.dumps(aggregate, indent=2))
    print(f"\n=> {out_path}")


if __name__ == "__main__":
    main()
