"""Local rank-agent transport for the FluidFT control plane."""

from __future__ import annotations

import http.client
import json
import os
import socket
import time
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlencode

from fluidft.control.plane import ControlPlaneMixin
from fluidft.control.protocol import jsonable as _jsonable


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path: str | Path, timeout: float = 2.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self.socket_path = str(socket_path)

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self.socket_path)
        self.sock = sock


class LocalAgentControlPlane(ControlPlaneMixin):
    """ControlPlane implementation backed by a rank-local Unix socket agent."""

    def __init__(
        self,
        socket_path: str | Path,
        *,
        run_id: str = "default",
        rank: int | None = None,
        timeout: float = 2.0,
        stream_timeout: float | None = None,
        poll_interval: float = 0.25,
    ) -> None:
        self.socket_path = str(socket_path)
        self.run_id = str(run_id)
        self.rank = rank
        self.timeout = float(timeout)
        self.stream_timeout = float(
            stream_timeout
            if stream_timeout is not None
            else os.environ.get("FLUIDFT_STREAM_TIMEOUT_S", "30")
        ) + 5.0
        self.poll_interval = float(poll_interval)

    @property
    def enabled(self) -> bool:
        return bool(self.socket_path)

    def event(self, kind: str, **payload: Any) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        body = {
            "kind": kind,
            "run_id": self.run_id,
            "timestamp": time.time(),
            **_jsonable(payload),
        }
        if self.rank is not None and "rank" not in body:
            body["rank"] = self.rank
        return self._json_request("POST", "/v1/events", body)

    def register_rank(self, **payload: Any) -> dict[str, Any] | None:
        return self.event("rank_registered", **payload)

    def heartbeat(self, **payload: Any) -> dict[str, Any] | None:
        return self.event("heartbeat", **payload)

    def events_after(self, seq: int) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        payload = self._json_request("GET", f"/v1/events?{urlencode({'after': int(seq)})}")
        return list(payload.get("events", [])) if isinstance(payload, dict) else []

    def stream_events(self, after_seq: int = 0) -> Iterable[dict[str, Any]]:
        yield from self._stream_or_poll("/v1/events/stream", after_seq, self.events_after)

    def stream_commands(
        self,
        rank: int | None = None,
        after_seq: int = 0,
    ) -> Iterable[dict[str, Any]]:
        query = {"after": int(after_seq)}
        if rank is not None:
            query["rank"] = int(rank)
        elif self.rank is not None:
            query["rank"] = int(self.rank)
        path = f"/v1/commands/stream?{urlencode(query)}"
        yield from self._sse(path, fallback=lambda: self._commands_after(after_seq))

    def ack_command(
        self,
        command_id: str | None = None,
        **payload: Any,
    ) -> dict[str, Any] | None:
        body = {"run_id": self.run_id, **_jsonable(payload)}
        if command_id is not None:
            body["command_id"] = command_id
        if self.rank is not None and "rank" not in body:
            body["rank"] = self.rank
        return self._json_request("POST", "/v1/commands/ack", body)

    def membership(self) -> dict[str, Any] | None:
        payload = self._json_request("GET", "/v1/membership")
        return payload if isinstance(payload, dict) else None

    def state(self) -> dict[str, Any] | None:
        return self.membership()

    def healthz(self) -> dict[str, Any] | None:
        payload = self._json_request("GET", "/healthz")
        return payload if isinstance(payload, dict) else None

    def commands_after(self, seq: int) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        return self._commands_after(seq)

    def _commands_after(self, seq: int) -> list[dict[str, Any]]:
        payload = self._json_request("GET", f"/v1/commands?{urlencode({'after': int(seq)})}")
        return list(payload.get("commands", [])) if isinstance(payload, dict) else []

    def _stream_or_poll(
        self,
        path: str,
        after_seq: int,
        poller,
    ) -> Iterable[dict[str, Any]]:
        yield from self._sse(
            f"{path}?{urlencode({'after': int(after_seq)})}",
            fallback=lambda: poller(after_seq),
        )

    def _sse(self, path: str, *, fallback) -> Iterable[dict[str, Any]]:
        try:
            conn = _UnixHTTPConnection(self.socket_path, timeout=self.stream_timeout)
            conn.request("GET", path, headers={"accept": "text/event-stream"})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"agent stream failed with HTTP {response.status}")
            data_lines: list[str] = []
            while True:
                raw = response.readline()
                if raw == b"":
                    break
                line = raw.decode("utf-8").rstrip("\r\n")
                if not line:
                    if data_lines:
                        yield json.loads("\n".join(data_lines))
                        data_lines.clear()
                    continue
                if line.startswith("data:"):
                    data_lines.append(line[5:].strip())
        except Exception:
            yield from fallback()

    def _json_request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
    ) -> Any:
        conn = _UnixHTTPConnection(self.socket_path, timeout=self.timeout)
        data = json.dumps(body or {}).encode("utf-8") if body is not None else None
        headers = {"content-type": "application/json"} if body is not None else {}
        conn.request(method, path, body=data, headers=headers)
        response = conn.getresponse()
        payload = response.read()
        if response.status >= 400:
            raise RuntimeError(payload.decode("utf-8") or f"agent HTTP {response.status}")
        if not payload:
            return {}
        return json.loads(payload.decode("utf-8"))


__all__ = ["LocalAgentControlPlane"]
