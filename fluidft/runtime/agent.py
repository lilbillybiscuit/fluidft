"""Node/rank-local heartbeat helper."""

from __future__ import annotations

import json
import os
import threading
import time
from urllib import request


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
                body = json.dumps({"job_id": self.job_id, "pid": os.getpid()}).encode()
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


__all__ = ["Heartbeat"]
