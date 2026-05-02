"""Node/rank-local heartbeat helper and lightweight rank control agent."""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib import request
from urllib.parse import parse_qs, urlencode, urlparse


@dataclass
class ManagedWorker:
    command: tuple[str, ...]
    process: subprocess.Popen
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def pid(self) -> int:
        return int(self.process.pid)

    def terminate(self, sig: int = signal.SIGTERM, timeout_s: float = 10.0) -> int:
        if self.process.poll() is None:
            self.process.send_signal(sig)
            try:
                return int(self.process.wait(timeout=timeout_s))
            except subprocess.TimeoutExpired:
                self.process.kill()
                return int(self.process.wait(timeout=timeout_s))
        return int(self.process.returncode)


class Heartbeat:
    def __init__(
        self,
        coordinator_url: str,
        *,
        job_id: str = "default",
        rank: int | None = None,
        interval_s: float = 1.0,
    ) -> None:
        self.coordinator_url = coordinator_url.rstrip("/")
        self.job_id = job_id
        self.rank = int(os.environ.get("RANK", "0") if rank is None else rank)
        self.interval_s = float(interval_s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                body = json.dumps(self._payload()).encode()
                req = request.Request(
                    f"{self.coordinator_url}/v1/ranks/{self.rank}/heartbeat",
                    data=body,
                    headers={"content-type": "application/json"},
                    method="POST",
                )
                request.urlopen(req, timeout=2).read()
            except Exception:
                pass
            time.sleep(self.interval_s)

    def _payload(self) -> dict:
        return {
            "job_id": self.job_id,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "rank": self.rank,
            "world_size": _int_env("WORLD_SIZE", 1),
            "local_rank": _int_env("LOCAL_RANK", self.rank),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }


class WorkerAgent:
    """Rank-local process launcher used by external recovery coordinators."""

    def __init__(self) -> None:
        self.workers: dict[str, ManagedWorker] = {}

    def launch_worker(
        self,
        worker_id: str,
        command: list[str] | tuple[str, ...],
        *,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
    ) -> ManagedWorker:
        if worker_id in self.workers and self.workers[worker_id].process.poll() is None:
            raise RuntimeError(f"worker already running: {worker_id}")
        merged_env = os.environ.copy()
        if env:
            merged_env.update({str(k): str(v) for k, v in env.items()})
        process = subprocess.Popen(
            tuple(str(item) for item in command),
            cwd=cwd,
            env=merged_env,
            start_new_session=True,
        )
        worker = ManagedWorker(tuple(str(item) for item in command), process)
        self.workers[worker_id] = worker
        return worker

    def terminate_worker(
        self,
        worker_id: str,
        *,
        sig: int = signal.SIGTERM,
        timeout_s: float = 10.0,
    ) -> int:
        worker = self.workers[worker_id]
        return worker.terminate(sig=sig, timeout_s=timeout_s)


@dataclass
class RankAgentState:
    run_id: str
    rank: int
    world_size: int
    bootstrap_url: str
    parent_url: str = ""
    epoch: int = 0
    after_seq: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)
    commands: list[dict[str, Any]] = field(default_factory=list)
    membership: dict[str, Any] = field(default_factory=dict)
    parent_pid: int | None = None
    trainer_exit_emitted: bool = False


class RankControlAgent:
    """Per-rank local control agent.

    The agent exposes a Unix-socket HTTP API to the trainer and forwards events
    to a bootstrap/aggregator over ordinary HTTP.
    """

    def __init__(
        self,
        *,
        run_id: str,
        rank: int,
        world_size: int,
        bootstrap_url: str,
        socket_path: str | Path,
        wal_path: str | Path | None = None,
        parent_pid: int | None = None,
        stream_timeout_s: float | None = None,
        stream_keepalive_s: float | None = None,
    ) -> None:
        self.state = RankAgentState(
            run_id=str(run_id),
            rank=int(rank),
            world_size=int(world_size),
            bootstrap_url=bootstrap_url.rstrip("/"),
            parent_url=bootstrap_url.rstrip("/"),
            parent_pid=parent_pid,
        )
        self.socket_path = Path(socket_path)
        self.wal_path = Path(wal_path) if wal_path else self.socket_path.with_suffix(".jsonl")
        self._condition = threading.Condition(threading.Lock())
        self._lock = self._condition
        self._stop = threading.Event()
        self._server: ThreadingHTTPServer | None = None
        self.stream_timeout_s = float(
            stream_timeout_s
            if stream_timeout_s is not None
            else os.environ.get("FLUIDFT_STREAM_TIMEOUT_S", "30")
        )
        self.stream_keepalive_s = float(
            stream_keepalive_s
            if stream_keepalive_s is not None
            else os.environ.get("FLUIDFT_STREAM_KEEPALIVE_S", "10")
        )
        self._load_wal()

    def join(self) -> dict[str, Any]:
        if not self.state.bootstrap_url:
            return self.state.membership
        response = self._upstream_json(
            "POST",
            "/v1/join",
            {
                "run_id": self.state.run_id,
                "rank": self.state.rank,
                "world_size": self.state.world_size,
                "pid": os.getpid(),
                "parent_pid": self.state.parent_pid,
                "host": socket.gethostname(),
            },
            base_url=self.state.bootstrap_url,
        )
        with self._lock:
            self.state.membership = response
            self.state.parent_url = str(response.get("parent") or self.state.bootstrap_url).rstrip("/")
            self.state.epoch = int(response.get("epoch", self.state.epoch))
            self.state.after_seq = int(response.get("after_seq", self.state.after_seq))
        return response

    def serve_forever(self) -> None:
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        if self.socket_path.exists():
            self.socket_path.unlink()
        self.join()
        self._start_parent_monitor()
        server = _UnixThreadingHTTPServer(str(self.socket_path), self._handler())
        self._server = server
        server.serve_forever()

    def shutdown(self) -> None:
        self._stop.set()
        if self._server is not None:
            self._server.shutdown()

    def _start_parent_monitor(self) -> None:
        if self.state.parent_pid is None:
            return
        thread = threading.Thread(target=self._parent_monitor_loop, daemon=True)
        thread.start()

    def _parent_monitor_loop(self) -> None:
        assert self.state.parent_pid is not None
        # 100 ms cadence: tight enough that survivors blocked in NCCL get
        # aborted within ~detection-window of a peer's hard kill, loose
        # enough that the agent stays cheap. The watchdog emits both
        # ``rank_failed`` (for the abort path) and ``trainer_exited``
        # (legacy compatibility) on the same observation.
        while not self._stop.wait(0.1):
            if _pid_exists(self.state.parent_pid):
                continue
            with self._lock:
                if self.state.trainer_exit_emitted:
                    return
                self.state.trainer_exit_emitted = True
            self.record_event(
                {
                    "kind": "rank_failed",
                    "rank": self.state.rank,
                    "parent_pid": self.state.parent_pid,
                    "reason": "parent_pid_gone",
                }
            )
            self.record_event(
                {
                    "kind": "trainer_exited",
                    "parent_pid": self.state.parent_pid,
                }
            )
            return

    def record_event(self, body: dict[str, Any]) -> dict[str, Any]:
        event = {
            "run_id": self.state.run_id,
            "rank": self.state.rank,
            "epoch": self.state.epoch,
            "event_id": body.get("event_id") or f"{self.state.run_id}:{self.state.rank}:{time.time_ns()}",
            "ts": time.time(),
            **body,
        }
        try:
            response = self._upstream_json("POST", "/v1/events", event)
        except Exception:
            response = {**event, "seq": self._next_local_seq(), "stale": True}
        self._append_event(response)
        return response

    def events_after(self, seq: int) -> list[dict[str, Any]]:
        with self._lock:
            return [
                event
                for event in self.state.events
                if int(event.get("seq", 0)) > int(seq)
            ]

    def commands_after(self, seq: int) -> list[dict[str, Any]]:
        query = urlencode(
            {
                "run_id": self.state.run_id,
                "rank": self.state.rank,
                "after": int(seq),
            }
        )
        try:
            payload = self._upstream_json("GET", f"/v1/commands?{query}")
            commands = list(payload.get("commands", []))
            self._merge_commands(commands)
        except Exception:
            pass
        with self._lock:
            return [
                command
                for command in self.state.commands
                if int(command.get("seq", 0)) > int(seq)
            ]

    def ack_command(self, body: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "run_id": self.state.run_id,
            "rank": self.state.rank,
            **body,
        }
        try:
            return self._upstream_json("POST", "/v1/commands/ack", payload)
        except Exception:
            return {"ok": False, "stale": True, "payload": payload}

    def membership(self) -> dict[str, Any]:
        with self._lock:
            return {
                "run_id": self.state.run_id,
                "rank": self.state.rank,
                "world_size": self.state.world_size,
                "epoch": self.state.epoch,
                "parent": self.state.parent_url,
                **self.state.membership,
            }

    def _handler(self):
        agent = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                agent._handle(self)

            def do_POST(self):
                agent._handle(self)

            def log_message(self, fmt, *args):
                return

        return Handler

    def _handle(self, handler: BaseHTTPRequestHandler) -> None:
        parsed = urlparse(handler.path)
        path = parsed.path.strip("/").split("/")
        query = parse_qs(parsed.query)
        body = self._read_json(handler)
        try:
            if path == ["healthz"]:
                self._send(handler, {"ok": True, "rank": self.state.rank})
            elif path == ["v1", "events"] and handler.command == "POST":
                self._send(handler, self.record_event(body))
            elif path == ["v1", "events"] and handler.command == "GET":
                after = int(query.get("after", ["0"])[0])
                self._send(handler, {"events": self.events_after(after)})
            elif path == ["v1", "events", "stream"] and handler.command == "GET":
                after = int(query.get("after", ["0"])[0])
                self._send_sse_wait(handler, lambda: self.events_after(after))
            elif path == ["v1", "commands"] and handler.command == "GET":
                after = int(query.get("after", ["0"])[0])
                self._send(handler, {"commands": self.commands_after(after)})
            elif path == ["v1", "commands", "stream"] and handler.command == "GET":
                after = int(query.get("after", ["0"])[0])
                self._send_sse_wait(handler, lambda: self.commands_after(after))
            elif path == ["v1", "commands", "ack"] and handler.command == "POST":
                self._send(handler, self.ack_command(body))
            elif path == ["v1", "membership"] and handler.command == "GET":
                self._send(handler, self.membership())
            else:
                self._send(handler, {"error": "not_found", "path": path}, 404)
        except Exception as exc:
            self._send(handler, {"error": repr(exc)}, 500)

    def _append_event(self, event: dict[str, Any]) -> None:
        with self._lock:
            self.state.events.append(event)
            self._write_wal({"type": "event", "record": event})
            self._condition.notify_all()

    def _merge_commands(self, commands: list[dict[str, Any]]) -> None:
        with self._lock:
            seen = {str(command.get("event_id")) for command in self.state.commands}
            for command in commands:
                event_id = str(command.get("event_id"))
                if event_id not in seen:
                    self.state.commands.append(command)
                    self._write_wal({"type": "command", "record": command})
                    seen.add(event_id)
            if commands:
                self._condition.notify_all()

    def _next_local_seq(self) -> int:
        with self._lock:
            seqs = [int(event.get("seq", 0)) for event in self.state.events]
            return (max(seqs) if seqs else 0) + 1

    def _upstream_json(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        base_url: str | None = None,
    ) -> dict[str, Any]:
        base = (base_url or self.state.parent_url).rstrip("/")
        if not base:
            raise RuntimeError("rank agent has no upstream parent")
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = request.Request(
            f"{base}{path}",
            data=data,
            headers={"content-type": "application/json"} if data is not None else {},
            method=method,
        )
        with request.urlopen(req, timeout=2) as response:
            payload = response.read()
        return json.loads(payload.decode("utf-8")) if payload else {}

    def _read_json(self, handler: BaseHTTPRequestHandler) -> dict[str, Any]:
        length = int(handler.headers.get("content-length", "0") or "0")
        if not length:
            return {}
        return json.loads(handler.rfile.read(length).decode("utf-8"))

    def _send(self, handler: BaseHTTPRequestHandler, payload: Any, status: int = 200) -> None:
        data = json.dumps(payload, sort_keys=True).encode("utf-8")
        handler.send_response(status)
        handler.send_header("content-type", "application/json")
        handler.send_header("content-length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)

    def _send_sse(self, handler: BaseHTTPRequestHandler, records: list[dict[str, Any]]) -> None:
        body = b"".join(
            f"data: {json.dumps(record, sort_keys=True)}\n\n".encode("utf-8")
            for record in records
        )
        handler.send_response(200)
        handler.send_header("content-type", "text/event-stream")
        handler.send_header("cache-control", "no-cache")
        handler.send_header("content-length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _send_sse_wait(self, handler: BaseHTTPRequestHandler, records_factory) -> None:
        handler.send_response(200)
        handler.send_header("content-type", "text/event-stream")
        handler.send_header("cache-control", "no-cache")
        handler.end_headers()
        deadline = time.time() + self.stream_timeout_s
        next_keepalive = time.time() + self.stream_keepalive_s
        while True:
            records = records_factory()
            if records:
                for record in records:
                    handler.wfile.write(
                        f"data: {json.dumps(record, sort_keys=True)}\n\n".encode("utf-8")
                    )
                handler.wfile.flush()
                return
            now = time.time()
            if now >= deadline:
                return
            if now >= next_keepalive:
                handler.wfile.write(b": keep-alive\n\n")
                handler.wfile.flush()
                next_keepalive = now + self.stream_keepalive_s
            with self._condition:
                self._condition.wait(timeout=min(0.25, max(0.0, deadline - now)))

    def _write_wal(self, record: dict[str, Any]) -> None:
        self.wal_path.parent.mkdir(parents=True, exist_ok=True)
        with self.wal_path.open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    def _load_wal(self) -> None:
        if not self.wal_path.exists():
            return
        for line in self.wal_path.read_text().splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("type") == "event":
                self.state.events.append(dict(item["record"]))
            elif item.get("type") == "command":
                self.state.commands.append(dict(item["record"]))


class _UnixThreadingHTTPServer(ThreadingHTTPServer):
    address_family = socket.AF_UNIX

    def server_bind(self) -> None:
        ThreadingHTTPServer.server_bind(self)
        os.chmod(self.server_address, 0o600)


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _pid_exists(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, default=_int_env("RANK", 0))
    parser.add_argument("--world-size", type=int, default=_int_env("WORLD_SIZE", 1))
    parser.add_argument("--run-id", default=os.environ.get("FLUIDFT_RUN_ID", "default"))
    parser.add_argument("--bootstrap", default=os.environ.get("FLUIDFT_BOOTSTRAP_ADDR", ""))
    parser.add_argument("--socket", required=True)
    parser.add_argument("--wal", default=None)
    parser.add_argument("--parent-pid", type=int, default=None)
    parser.add_argument("--stream-timeout-s", type=float, default=None)
    parser.add_argument("--stream-keepalive-s", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    agent = RankControlAgent(
        run_id=args.run_id,
        rank=args.rank,
        world_size=args.world_size,
        bootstrap_url=args.bootstrap,
        socket_path=args.socket,
        wal_path=args.wal,
        parent_pid=args.parent_pid,
        stream_timeout_s=args.stream_timeout_s,
        stream_keepalive_s=args.stream_keepalive_s,
    )
    print(f"fluid rank agent listening on unix://{args.socket}", flush=True)
    agent.serve_forever()


if __name__ == "__main__":
    main()


__all__ = [
    "Heartbeat",
    "ManagedWorker",
    "RankControlAgent",
    "RankAgentState",
    "WorkerAgent",
    "main",
]
