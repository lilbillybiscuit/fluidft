"""Orchestrate the peer-recovery demo.

Procedure:
  1. Pick two free ports (master_port for phase 1, phase2_port for phase 3).
  2. Spawn rank 0 and rank 1 with master_port. Wait until both rank logs
     contain `phase1_ready`.
  3. Spawn the supervisor on the rank PIDs, plus an external killer that
     SIGKILLs rank 1 between steps 2 and 4.
  4. Wait for the supervisor's `failure_signal.json`.
  5. Spawn a fresh rank-1 process (with --is-new-rank1) on the same GPU.
     Then write `phase2_port.txt` with the new port.
  6. Both rank 0 and the new rank 1 enter Phase 3 — peer transfer + 4 more
     training steps.
  7. Aggregate results.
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

HERE = Path(__file__).resolve().parent
THREE_WAY = HERE.parent / "3way"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", default="runs/peer_recovery")
    p.add_argument("--warmup-steps", type=int, default=4)
    p.add_argument("--cont-steps", type=int, default=4)
    p.add_argument("--kill-after-min-s", type=float, default=10.0)
    p.add_argument("--kill-after-max-s", type=float, default=18.0)
    p.add_argument("--seed", type=int, default=2024)
    return p.parse_args()


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def wait_for_event(out_dir: Path, world: int, event_name: str,
                    *, timeout_s: float = 180.0,
                    only_ranks: list[int] | None = None) -> bool:
    deadline = time.time() + timeout_s
    target = list(range(world)) if only_ranks is None else only_ranks
    while time.time() < deadline:
        ready = 0
        for r in target:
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
        if ready >= len(target):
            return True
        time.sleep(0.5)
    return False


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_root) / time.strftime("%Y%m%d_%H%M%S")
    out_root.mkdir(parents=True, exist_ok=True)
    out_dir = out_root
    pid_dir = out_dir / "pids"
    pid_dir.mkdir(parents=True, exist_ok=True)

    master_port = free_port()
    phase2_port = free_port()
    while phase2_port == master_port:
        phase2_port = free_port()
    phase2_port_file = out_dir / "phase2_port.txt"
    signal_path = out_dir / "failure_signal.json"

    env_base = os.environ.copy()
    env_base["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
    env_base["TORCH_NCCL_DUMP_ON_TIMEOUT"] = "0"
    env_base["TORCH_NCCL_ENABLE_MONITORING"] = "0"
    env_base["NCCL_TIMEOUT"] = "30000"
    env_base["TOKENIZERS_PARALLELISM"] = "false"
    env_base["FLUIDFT_DCP_NO_DIST"] = "1"

    # --- Phase 1 launch -------------------------------------------------
    print(f"[orch] launching initial cohort on ports master={master_port}, "
          f"phase2={phase2_port}", flush=True)
    procs: list[subprocess.Popen] = []
    for r in range(2):
        env = env_base.copy()
        env["RANK"] = str(r)
        env["LOCAL_RANK"] = str(r)
        env["WORLD_SIZE"] = "2"
        cmd = [sys.executable, str(HERE / "run_rank.py"),
               "--rank", str(r), "--world", "2",
               "--out-dir", str(out_dir),
               "--master-port", str(master_port),
               "--phase2-port-file", str(phase2_port_file),
               "--signal-path", str(signal_path),
               "--warmup-steps", str(args.warmup_steps),
               "--cont-steps", str(args.cont_steps)]
        log = (out_dir / f"rank_{r}.log").open("w")
        procs.append(subprocess.Popen(cmd, env=env, stdout=log,
                                       stderr=subprocess.STDOUT))

    if not wait_for_event(out_dir, 2, "phase1_ready", timeout_s=180):
        print("[orch] timed out waiting for phase1_ready", flush=True)
        for p in procs:
            p.terminate()
        sys.exit(1)
    print("[orch] both ranks reached phase1_ready", flush=True)

    # --- Spawn supervisor + external killer for rank 1 -----------------
    sup_log = out_dir / "supervisor.jsonl"
    sup_cmd = [sys.executable, str(THREE_WAY / "supervisor.py"),
               "--pid-dir", str(pid_dir), "--world", "2",
               "--signal-path", str(signal_path),
               "--log", str(sup_log)]
    supervisor = subprocess.Popen(sup_cmd, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)

    kill_cmd = [sys.executable, str(THREE_WAY / "external_killer.py"),
                "--pid-dir", str(pid_dir), "--world", "2",
                "--exclude", "0",  # never kill rank 0 — it owns the state
                "--kill-after-min-s", str(args.kill_after_min_s),
                "--kill-after-max-s", str(args.kill_after_max_s),
                "--seed", str(args.seed),
                "--log", str(out_dir / "killer.jsonl")]
    killer = subprocess.Popen(kill_cmd, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
    print("[orch] supervisor + killer armed", flush=True)

    # --- Wait for supervisor to detect the kill -----------------------
    print("[orch] waiting for failure signal …", flush=True)
    deadline = time.time() + 180
    while time.time() < deadline:
        if signal_path.exists():
            break
        time.sleep(0.2)
    if not signal_path.exists():
        print("[orch] no failure signal — aborting", flush=True)
        sys.exit(2)
    sig_t = time.time()
    print(f"[orch] failure signal observed after {sig_t - time.time():.2f}s",
          flush=True)

    # --- Wait for the dead rank's process to actually exit -------------
    procs[1].wait(timeout=15)

    # --- Spawn a fresh, empty rank 1 ---------------------------------
    print("[orch] spawning fresh empty rank 1 (no checkpoint reload)", flush=True)
    new_rank1_env = env_base.copy()
    new_rank1_env["RANK"] = "1"
    new_rank1_env["LOCAL_RANK"] = "1"
    new_rank1_env["WORLD_SIZE"] = "2"
    cmd = [sys.executable, str(HERE / "run_rank.py"),
           "--rank", "1", "--world", "2",
           "--out-dir", str(out_dir),
           "--master-port", str(master_port),
           "--phase2-port-file", str(phase2_port_file),
           "--signal-path", str(signal_path),
           "--warmup-steps", str(args.warmup_steps),
           "--cont-steps", str(args.cont_steps),
           "--is-new-rank1"]
    log = (out_dir / "rank_1_new.log").open("w")
    new_rank1 = subprocess.Popen(cmd, env=new_rank1_env, stdout=log,
                                  stderr=subprocess.STDOUT)
    procs[1] = new_rank1
    spawn_t = time.time()

    # Give the new rank 1 a moment to register its PID; then publish phase2_port
    # so both ranks rendezvous.
    time.sleep(2.0)
    phase2_port_file.write_text(str(phase2_port))
    print(f"[orch] published phase2_port={phase2_port}", flush=True)

    # --- Wait for both ranks to finish ---------------------------------
    for p in procs:
        try:
            p.wait(timeout=180)
        except subprocess.TimeoutExpired:
            p.kill()
    try:
        if supervisor.poll() is None:
            supervisor.terminate()
    except Exception:
        pass
    killer.wait()

    end_t = time.time()
    summary = {
        "spawn_to_finish_s": end_t - spawn_t,
        "exit_codes": [p.returncode for p in procs],
        "out_dir": str(out_dir),
    }
    (out_dir / "orchestrator_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[orch] done; out_dir={out_dir}", flush=True)


if __name__ == "__main__":
    main()
