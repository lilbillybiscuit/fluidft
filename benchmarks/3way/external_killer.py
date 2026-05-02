"""External SIGKILL injector.

Runs as a *separate* process. Picks a random victim rank and wall-clock time,
then SIGKILLs that rank. The training script does NOT poll for the kill or
coordinate with this process — failures are fully external.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import time
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pid-dir", required=True, help="Dir containing rank_<N>.pid files")
    p.add_argument("--world", type=int, required=True)
    p.add_argument("--exclude", default="0", help="Comma-sep ranks not to kill (e.g. coord rank)")
    p.add_argument("--kill-after-min-s", type=float, default=10.0)
    p.add_argument("--kill-after-max-s", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=int(os.environ.get("KILL_SEED", "1234")))
    p.add_argument("--log", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    excluded = {int(x) for x in args.exclude.split(",") if x.strip()}
    candidates = [r for r in range(args.world) if r not in excluded]
    victim = rng.choice(candidates)
    delay = rng.uniform(args.kill_after_min_s, args.kill_after_max_s)
    log_path = Path(args.log)
    pid_dir = Path(args.pid_dir)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as h:
        h.write(json.dumps({"event": "killer_start", "victim": victim, "delay_s": delay,
                            "ts": time.time()}) + "\n")

    time.sleep(delay)
    pid_file = pid_dir / f"rank_{victim}.pid"
    if not pid_file.exists():
        with log_path.open("a") as h:
            h.write(json.dumps({"event": "no_pid_file", "victim": victim, "ts": time.time()}) + "\n")
        return

    pid = int(pid_file.read_text().strip())
    try:
        os.kill(pid, signal.SIGKILL)
        with log_path.open("a") as h:
            h.write(json.dumps({"event": "sigkill_sent", "victim": victim, "pid": pid,
                                "ts": time.time()}) + "\n")
    except ProcessLookupError:
        with log_path.open("a") as h:
            h.write(json.dumps({"event": "process_already_gone", "victim": victim, "pid": pid,
                                "ts": time.time()}) + "\n")


if __name__ == "__main__":
    main()
