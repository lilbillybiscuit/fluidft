"""Naive baseline orchestrator: identical fluidft trainer but with NO
supervisor and NO failure_signal.json -- so detection is left entirely on
PyTorch's NCCL watchdog cycle. The kill is still issued by the same external
killer used for the fluidft/nvrx runs; only the out-of-band detection plumbing
is removed. This is the configuration the thesis's "naive" row reports.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from orchestrate import (  # noqa: E402
    free_port, spawn_external_killer, summarize_results, wait_for_event,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", default="runs/bench_3way_naive")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--world", type=int, default=8)
    p.add_argument("--kill-after-min-s", type=float, default=6.0)
    p.add_argument("--kill-after-max-s", type=float, default=14.0)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--timeout-s", type=float, default=240.0)
    args = p.parse_args()

    out_root = Path(args.out_root) / time.strftime("%Y%m%d_%H%M%S")
    out_dir = out_root / "naive"
    pid_dir = out_dir / "pids"
    pid_dir.mkdir(parents=True, exist_ok=True)
    master_port = free_port()
    procs = []
    env = os.environ.copy()
    env["MASTER_ADDR"] = "127.0.0.1"
    env["MASTER_PORT"] = str(master_port)
    env["WORLD_SIZE"] = str(args.world)
    env["FLUIDFT_DCP_NO_DIST"] = "1"
    env.setdefault("DP_SIZE", "2")
    env.setdefault("TP_SIZE", "4")
    # No supervisor -> rely entirely on NCCL watchdog. Use the stock 30 s
    # NCCL timeout and ENABLE the flight-recorder dump for a faithful naive
    # measurement (this is what stock PyTorch does by default).
    env["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
    env["NCCL_TIMEOUT"] = "30000"

    for r in range(args.world):
        e = env.copy()
        e["RANK"] = str(r)
        e["LOCAL_RANK"] = str(r)
        cmd = [sys.executable, str(HERE / "run_fluidft.py"),
               "--steps", str(args.steps), "--out-dir", str(out_dir)]  # NO --signal-path
        log = (out_dir / f"rank_{r}.log").open("w")
        procs.append(subprocess.Popen(cmd, env=e, stdout=log, stderr=subprocess.STDOUT))

    wait_for_event(out_dir, args.world, "model_ready", timeout_s=180)
    killer = spawn_external_killer(world=args.world, pid_dir=pid_dir,
                                    log_path=out_dir / "killer.jsonl",
                                    kill_min_s=args.kill_after_min_s,
                                    kill_max_s=args.kill_after_max_s,
                                    seed=args.seed, exclude_ranks=[0])

    end = time.time() + args.timeout_s
    for p in procs:
        try:
            p.wait(timeout=max(1, end - time.time()))
        except subprocess.TimeoutExpired:
            p.kill()
    killer.wait()
    res = summarize_results(out_dir, world=args.world, framework="naive")
    (out_root / "comparison.json").write_text(json.dumps(
        {"args": vars(args), "results": {"naive": res}}, indent=2))
    print(f"=> {out_root/'comparison.json'}")
    print(f"   ranks_progressed={res.get('ranks_progressed')} "
          f"max_steps={res.get('max_completed_steps')} "
          f"recovery_s={res.get('recovery_latency_s')}")


if __name__ == "__main__":
    main()
