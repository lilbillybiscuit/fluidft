"""External rank supervisor — fluidft's analog of torchelastic's elastic agent.

Polls every rank's PID at high frequency. When a PID disappears, writes a
`failure_signal.json` file that ranks read between steps. This sidesteps
NCCL's 80-second watchdog cycle (20s collective timeout + 60s dump cycle),
matching NVRx's ft_launcher detection model.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--pid-dir", required=True)
    p.add_argument("--world", type=int, required=True)
    p.add_argument("--signal-path", required=True,
                   help="JSON file written when a rank death is detected")
    p.add_argument("--poll-interval-s", type=float, default=0.1)
    p.add_argument("--log", required=True)
    return p.parse_args()


def alive(pid: int) -> bool:
    """True iff the process exists AND is not a zombie.

    `os.kill(pid, 0)` returns success even for zombies. Reaped-but-not-yet-
    waited child processes appear alive that way. We therefore parse
    `/proc/<pid>/status` and reject 'Z' state.
    """
    if pid <= 0:
        return False
    try:
        with open(f"/proc/{pid}/status") as h:
            for line in h:
                if line.startswith("State:"):
                    state = line.split(":", 1)[1].strip().split()[0]
                    return state not in ("Z", "X")
    except FileNotFoundError:
        return False
    except Exception:
        # If we can't read the status, fall back to os.kill probe.
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    return True


def main() -> None:
    args = parse_args()
    pid_dir = Path(args.pid_dir)
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # Wait until all PID files are present.
    start = time.time()
    while time.time() - start < 120:
        files = sorted(pid_dir.glob("rank_*.pid"))
        if len(files) >= args.world:
            break
        time.sleep(0.5)

    rank_pid: dict[int, int] = {}
    for f in pid_dir.glob("rank_*.pid"):
        try:
            r = int(f.stem.split("_")[1])
            rank_pid[r] = int(f.read_text().strip())
        except Exception:
            pass

    with log_path.open("a") as h:
        h.write(json.dumps({"event": "supervisor_start", "rank_pid": rank_pid,
                            "ts": time.time()}) + "\n")

    sentinel = pid_dir.parent / "training_done"
    while True:
        # If training reached its target steps, stop polling.
        if sentinel.exists():
            with log_path.open("a") as h:
                h.write(json.dumps({"event": "training_done_seen",
                                     "ts": time.time()}) + "\n")
            return
        for r, pid in rank_pid.items():
            if not alive(pid):
                ts = time.time()
                payload = {"event": "rank_dead", "rank": r, "pid": pid, "ts": ts}
                Path(args.signal_path).write_text(json.dumps(payload))
                with log_path.open("a") as h:
                    h.write(json.dumps(payload) + "\n")
                return
        time.sleep(args.poll_interval_s)


if __name__ == "__main__":
    main()
