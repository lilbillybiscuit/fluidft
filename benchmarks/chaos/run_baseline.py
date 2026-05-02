"""No-fault baseline run that mirrors `chaos_driver.py` minus the chaos kicks.

Launches the same `benchmarks/3way/run_fluidft.py` cohort the chaos driver
launches, with the supervisor wired and an identical config, then waits
``--total-wall-s`` seconds before tearing the cohort down. Used as the
no-fault reference for the long chaos soak (Section ``sec:results-soak``):
we get a matched-duration loss / wall trace with zero kills against which
to compute the chaos run's effective goodput.

The intentional contract with ``chaos_driver.py``:
  - launches the same trainer module (``run_fluidft.py``) so the failure-
    detection and ckpt-marker code paths are present;
  - writes per-rank ``rank_<r>.jsonl`` step events in the same schema;
  - writes a ``chaos.jsonl`` log with a single ``{"event": "baseline_started"}``
    record so downstream analysis can branch on the file's contents without
    knowing which run it is.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
THREE_WAY = ROOT / "benchmarks" / "3way"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", default="runs/chaos_baseline")
    p.add_argument("--world", type=int, default=8)
    p.add_argument("--total-wall-s", type=float, default=600.0)
    p.add_argument("--total-steps", type=int, default=100_000)
    p.add_argument("--ckpt-every", type=int, default=8)
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    return p.parse_args()


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def wait_for_event(out_dir: Path, world: int, name: str,
                    timeout_s: float = 300.0) -> bool:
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


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_root) / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    pid_dir = out_dir / "pids"
    pid_dir.mkdir(parents=True, exist_ok=True)
    chaos_log = out_dir / "chaos.jsonl"

    print(f"[baseline] out_dir={out_dir}", flush=True)
    print(f"[baseline] model={args.model} world={args.world} "
          f"total_wall_s={args.total_wall_s}", flush=True)
    with chaos_log.open("a") as h:
        h.write(json.dumps({"event": "baseline_started",
                              "ts": time.time(),
                              "model": args.model,
                              "world": args.world,
                              "total_wall_s": args.total_wall_s}) + "\n")

    master_port = free_port()
    env_base = os.environ.copy()
    env_base.update({
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(master_port),
        "WORLD_SIZE": str(args.world),
        "FLUIDFT_DCP_NO_DIST": "1",
        "FLUIDFT_LIVE_RESHARD": "1",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
        "TORCH_NCCL_DUMP_ON_TIMEOUT": "0",
        "TORCH_NCCL_ENABLE_MONITORING": "0",
        "TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC": "30",
        "NCCL_TIMEOUT": "30000",
        "TOKENIZERS_PARALLELISM": "false",
        "BENCH_MODEL": args.model,
    })
    env_base.setdefault("DP_SIZE", "2")
    env_base.setdefault("TP_SIZE", "4")
    procs: list[subprocess.Popen] = []
    signal_path = out_dir / "failure_signal.json"
    for r in range(args.world):
        env = env_base.copy()
        env["RANK"] = str(r)
        env["LOCAL_RANK"] = str(r)
        cmd = [sys.executable, str(THREE_WAY / "run_fluidft.py"),
               "--steps", str(args.total_steps),
               "--out-dir", str(out_dir),
               "--ckpt-every", str(args.ckpt_every),
               "--signal-path", str(signal_path)]
        log = (out_dir / f"rank_{r}.log").open("w")
        procs.append(subprocess.Popen(cmd, env=env, stdout=log,
                                       stderr=subprocess.STDOUT))

    if not wait_for_event(out_dir, args.world, "model_ready", timeout_s=300):
        print("[baseline] cohort failed to come up", flush=True)
        for p in procs:
            p.terminate()
        sys.exit(1)

    bench_start = time.time()
    print(f"[baseline] cohort ready, training for {args.total_wall_s}s",
          flush=True)
    with chaos_log.open("a") as h:
        h.write(json.dumps({"event": "baseline_cohort_ready",
                              "ts": time.time()}) + "\n")

    try:
        while time.time() - bench_start < args.total_wall_s:
            if all(p.poll() is not None for p in procs):
                print("[baseline] cohort exited unexpectedly before wall cap",
                      flush=True)
                break
            time.sleep(2)
    except KeyboardInterrupt:
        print("[baseline] interrupted by user", flush=True)
    finally:
        wall_elapsed = time.time() - bench_start
        print(f"[baseline] tearing down at {wall_elapsed:.1f}s", flush=True)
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

    summary = {
        "out_dir": str(out_dir),
        "model": args.model,
        "world": args.world,
        "total_wall_s_target": args.total_wall_s,
        "wall_s": wall_elapsed,
    }
    (out_dir / "baseline_summary.json").write_text(
        json.dumps(summary, indent=2))
    print(f"[baseline] DONE: {wall_elapsed:.1f}s wall", flush=True)


if __name__ == "__main__":
    main()
