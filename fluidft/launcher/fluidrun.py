"""Local Fluid-RLC launcher."""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import threading
import time


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _pipe(prefix: str, stream) -> None:
    for line in iter(stream.readline, b""):
        print(f"{prefix} {line.decode().rstrip()}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fluidrun")
    parser.add_argument("--nproc-per-node", type=int, required=True)
    parser.add_argument("--coordinator-port", type=int, default=0)
    parser.add_argument("--job", default="default")
    parser.add_argument("--config", default=None)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("worker command is required")

    port = args.coordinator_port or _free_port()
    master_port = _free_port()
    coord = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "fluidft.runtime.coordinator",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    threading.Thread(target=_pipe, args=("[coord]", coord.stdout), daemon=True).start()
    time.sleep(0.5)
    url = f"http://127.0.0.1:{port}"
    procs: list[subprocess.Popen] = []
    try:
        for rank in range(args.nproc_per_node):
            env = os.environ.copy()
            env.update(
                {
                    "RANK": str(rank),
                    "LOCAL_RANK": str(rank),
                    "WORLD_SIZE": str(args.nproc_per_node),
                    "MASTER_ADDR": "127.0.0.1",
                    "MASTER_PORT": str(master_port),
                    "FLUID_COORDINATOR_URL": url,
                    "FLUID_JOB_ID": args.job,
                }
            )
            if args.config:
                env["FLUID_POLICY_CONFIG"] = args.config
            proc = subprocess.Popen(
                command,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            procs.append(proc)
            threading.Thread(target=_pipe, args=(f"[rank {rank}]", proc.stdout), daemon=True).start()
        exit_code = 0
        for proc in procs:
            code = proc.wait()
            if code != 0 and exit_code == 0:
                exit_code = code
        raise SystemExit(exit_code)
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
        if coord.poll() is None:
            coord.terminate()


if __name__ == "__main__":
    main(sys.argv[1:])
