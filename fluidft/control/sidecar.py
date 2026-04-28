"""One-rank sidecar process for FluidFT benchmark harnesses."""

from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import threading
import time
from typing import Any

from fluidft.control import ControlClient


def _signal_number(name: str) -> int:
    if name.isdigit():
        return int(name)
    return int(getattr(signal, name))


class RankSidecar:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.client = ControlClient(args.control_url, run_id=args.run_id)
        self.rank = args.rank
        self.proc: subprocess.Popen | None = None
        self._stop = threading.Event()
        self._last_seq = 0
        self._intentional_drop = False
        self._completion_seen = False

    def _env(self) -> dict[str, str]:
        env = os.environ.copy()
        env.update(
            {
                "RANK": str(self.rank),
                "WORLD_SIZE": str(self.args.world_size),
                "LOCAL_RANK": str(self.args.local_rank),
                "FLUIDFT_CONTROL_URL": self.args.control_url,
                "FLUIDFT_RUN_ID": self.args.run_id,
                "FLUIDFT_FRAMEWORK": self.args.framework,
            }
        )
        return env

    def _event_base(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "host": socket.gethostname(),
            "pid": self.proc.pid if self.proc is not None else None,
            "framework": self.args.framework,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }

    def start_trainer(self) -> None:
        self.proc = subprocess.Popen(self.args.command, env=self._env())
        registered = self.client.register_rank(**self._event_base()) or {}
        started = self.client.event("trainer_started", **self._event_base()) or {}
        self._last_seq = max(
            int(registered.get("seq", 0)),
            int(started.get("seq", 0)),
        )

    def heartbeat_loop(self) -> None:
        while not self._stop.is_set():
            status = self.proc.poll() if self.proc is not None else None
            self.client.heartbeat(
                **self._event_base(),
                trainer_status="running" if status is None else "exited",
                exit_code=status,
            )
            time.sleep(self.args.heartbeat_interval)

    def command_loop(self) -> None:
        while not self._stop.is_set():
            for event in self.client.events_after(self._last_seq):
                self._last_seq = max(self._last_seq, int(event["seq"]))
                if event.get("kind") in {
                    "trainer_complete",
                    "run_complete",
                    "run_aborted",
                }:
                    self._completion_seen = True
                if event.get("kind") != "sidecar_command":
                    continue
                if int(event.get("rank", -1)) != self.rank:
                    continue
                if event.get("command") == "kill":
                    self.kill_trainer(event.get("signal", "SIGKILL"))
                if event.get("command") == "abort":
                    self.kill_trainer(
                        event.get("signal", "SIGTERM"),
                        intentional=False,
                    )
            time.sleep(self.args.poll_interval)

    def kill_trainer(self, signal_name: str, *, intentional: bool = True) -> None:
        if self.proc is None or self.proc.poll() is not None:
            self.client.event(
                "kill_skipped",
                **self._event_base(),
                signal=signal_name,
                reason="trainer_not_running",
            )
            return
        sig = _signal_number(signal_name)
        intentional_frameworks = {
            name.strip()
            for name in os.environ.get(
                "FLUIDFT_INTENTIONAL_DROP_FRAMEWORKS", "fluidft"
            ).split(",")
            if name.strip()
        }
        if intentional and self.args.framework in intentional_frameworks:
            self._intentional_drop = True
        os.kill(self.proc.pid, sig)
        self.client.event(
            "trainer_killed" if intentional else "trainer_aborted",
            **self._event_base(),
            signal=signal_name,
        )

    def run(self) -> int:
        self.start_trainer()
        heartbeat = threading.Thread(target=self.heartbeat_loop, daemon=True)
        commands = threading.Thread(target=self.command_loop, daemon=True)
        heartbeat.start()
        commands.start()
        assert self.proc is not None
        exit_code = self.proc.wait()
        base = self._event_base()
        if exit_code != 0 and not self._intentional_drop:
            self.client.event(
                "trainer_failed",
                **base,
                exit_code=exit_code,
                signal=f"SIG{abs(exit_code)}" if exit_code < 0 else None,
            )
        self.client.event("trainer_exited", **base, exit_code=exit_code)
        if (
            self._intentional_drop
            and os.environ.get("FLUIDFT_PARK_INTENTIONAL_DROPS", "0") == "1"
        ):
            deadline = time.time() + float(
                os.environ.get("FLUIDFT_INTENTIONAL_DROP_PARK_TIMEOUT", "600")
            )
            while not self._completion_seen and time.time() < deadline:
                time.sleep(self.args.poll_interval)
        self._stop.set()
        heartbeat.join(timeout=2)
        commands.join(timeout=2)
        if self._intentional_drop and exit_code < 0:
            return 0
        if exit_code < 0:
            return 128 + abs(exit_code)
        return exit_code


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-url", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--local-rank", type=int, default=0)
    parser.add_argument("--framework", required=True)
    parser.add_argument("--heartbeat-interval", type=float, default=1.0)
    parser.add_argument("--poll-interval", type=float, default=0.25)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    if not args.command:
        parser.error("trainer command is required after --")
    return args


def main() -> None:
    args = parse_args()
    raise SystemExit(RankSidecar(args).run())


if __name__ == "__main__":
    main()
