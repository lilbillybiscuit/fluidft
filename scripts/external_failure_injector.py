#!/usr/bin/env python3
"""External failure injector for FluidFT Slurm validation jobs.

This process is intentionally independent from the FluidFT runtime. It polls
the coordinator for rank heartbeats, waits until a target step or delay, and
kills the selected worker PID with SIGKILL.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path
from urllib import request


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coordinator", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--after-step", type=int, default=1)
    parser.add_argument("--delay-s", type=float, default=0.0)
    parser.add_argument("--timeout-s", type=float, default=900.0)
    parser.add_argument("--log", required=True)
    return parser.parse_args(argv)


def get_json(base: str, path: str) -> dict:
    with request.urlopen(f"{base.rstrip('/')}{path}", timeout=5) as response:
        return json.loads(response.read().decode())


def post_json(base: str, path: str, body: dict) -> dict | None:
    data = json.dumps(body).encode()
    req = request.Request(
        f"{base.rstrip('/')}{path}",
        data=data,
        headers={"content-type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=5) as response:
            return json.loads(response.read().decode())
    except Exception:
        return None


def write_event(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps({"ts": time.time(), **row}, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    log_path = Path(args.log)
    local_host = socket.gethostname()
    deadline = time.time() + args.timeout_s
    if args.delay_s > 0:
        time.sleep(args.delay_s)

    write_event(log_path, {"kind": "injector_start", "rank": args.rank, "host": local_host})
    while time.time() < deadline:
        state = get_json(args.coordinator, f"/v1/jobs/{args.job_id}/state")
        rank_state = (state.get("ranks") or {}).get(str(args.rank))
        if not rank_state:
            time.sleep(1.0)
            continue
        step = int(rank_state.get("step", -1))
        pid = rank_state.get("pid")
        host = str(rank_state.get("host", ""))
        if step < args.after_step:
            time.sleep(1.0)
            continue
        if pid is None:
            write_event(log_path, {"kind": "injector_failed", "reason": "missing_pid", "rank_state": rank_state})
            return 2
        if host and host.split(".")[0] != local_host.split(".")[0]:
            write_event(
                log_path,
                {
                    "kind": "injector_failed",
                    "reason": "target_not_on_injector_host",
                    "target_host": host,
                    "injector_host": local_host,
                    "rank_state": rank_state,
                },
            )
            return 3
        post_json(
            args.coordinator,
            "/v1/events",
            {
                "job_id": args.job_id,
                "kind": "external_sigkill_planned",
                "rank": args.rank,
                "pid": int(pid),
                "step": step,
            },
        )
        os.kill(int(pid), signal.SIGKILL)
        write_event(log_path, {"kind": "sigkill_sent", "rank": args.rank, "pid": int(pid), "step": step})
        post_json(
            args.coordinator,
            "/v1/events",
            {
                "job_id": args.job_id,
                "kind": "external_sigkill_sent",
                "rank": args.rank,
                "pid": int(pid),
                "step": step,
            },
        )
        post_json(
            args.coordinator,
            "/v1/events",
            {
                "job_id": args.job_id,
                "kind": "loss",
                "rank": args.rank,
                "pid": int(pid),
                "step": step,
                "source": "external_sigkill_injector",
            },
        )
        return 0

    write_event(log_path, {"kind": "injector_timeout", "rank": args.rank})
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
