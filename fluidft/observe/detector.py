"""Detector adapter: translate fault/straggler signals into fluidft.Event.

Designed around a small EventSource protocol so we can plug in:
  - NVRx RankMonitorClient + straggler.Detector (production)
  - in-process mock sources (tests + the fault-injection harness)
  - custom user sources (heartbeat callbacks, cloud preemption notices)

The detector is pull-based: a background thread polls each registered source
at a fixed cadence and forwards events into the Session. This decouples event
production (which can be NCCL-driven, signal-driven, or polling) from event
consumption (the planner, on the main thread).
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Iterable, Optional, Protocol

if TYPE_CHECKING:
    from fluidft.observe.boundary import Session
    from fluidft.observe.events import Event
    from fluidft.compute.objects import Device

log = logging.getLogger("fluidft.detector")


class EventSource(Protocol):
    """A pollable source of fluidft.Event objects.

    `poll()` is called by the detector thread on each tick and must return any
    new events that have occurred since the last call. It must NOT block.
    """

    def poll(self) -> Iterable["Event"]:  # pragma: no cover - protocol
        ...


@dataclass
class DetectorConfig:
    poll_interval_s: float = 1.0
    straggler_alpha_threshold: float = 0.7
    enable_heartbeat: bool = True
    enable_straggler: bool = True


class Detector:
    """Aggregates several EventSources and forwards events into a Session."""

    def __init__(
        self,
        session: "Session",
        sources: Optional[list[EventSource]] = None,
        config: Optional[DetectorConfig] = None,
    ) -> None:
        self.session = session
        self.sources: list[EventSource] = list(sources or [])
        self.config = config or DetectorConfig()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def add_source(self, source: EventSource) -> None:
        self.sources.append(source)

    # -------------------------------------------------------------------------

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, name="fluidft-detector", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    # Synchronous tick — useful for tests that want deterministic timing.
    def tick(self) -> int:
        """Run one polling pass synchronously. Returns number of events delivered."""
        n = 0
        for src in self.sources:
            for ev in src.poll():
                self._emit(ev)
                n += 1
        return n

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.tick()
            time.sleep(self.config.poll_interval_s)

    def _emit(self, event: "Event") -> None:
        try:
            self.session.deliver(event)
        except Exception as exc:  # pragma: no cover
            log.error(f"detector: deliver failed for {event!r}: {exc}")


# -----------------------------------------------------------------------------
# NVRx adapters
# -----------------------------------------------------------------------------


class NvrxHeartbeatSource:
    """EventSource that reports Loss for ranks the NVRx server marks as dead.

    Wraps NVRx's RankMonitorClient. The client is created lazily on first
    poll(); if NVRx is not installed, polls are no-ops.

    The detector thread is also responsible for *sending* heartbeats — the
    user must call `tick_heartbeat()` from the training loop. (We don't send
    heartbeats automatically because that would make the detector thread the
    liveness signal, which defeats the point.)
    """

    def __init__(
        self,
        devices_by_rank: dict[int, "Device"],
        *,
        client_factory: Optional[Callable] = None,
    ) -> None:
        self.devices_by_rank = devices_by_rank
        self._client_factory = client_factory
        self._client = None

    def _get_client(self):
        if self._client is None and self._client_factory is not None:
            self._client = self._client_factory()
        if self._client is not None:
            return self._client
        # Lazy NVRx import.
        try:
            from nvidia_resiliency_ext.fault_tolerance import RankMonitorClient

            self._client = RankMonitorClient()
            self._client.init_workload_monitoring()
            log.info("NvrxHeartbeatSource: client initialized")
        except Exception as exc:
            log.warning(f"NvrxHeartbeatSource: NVRx unavailable ({exc})")
        return self._client

    def send_heartbeat(self) -> None:
        c = self._get_client()
        if c is not None and hasattr(c, "send_heartbeat"):
            try:
                c.send_heartbeat()
            except Exception:
                pass

    def poll(self) -> Iterable["Event"]:
        from fluidft.observe.events import Loss

        c = self._get_client()
        if c is None:
            return []
        events: list = []
        for attr in ("get_dead_ranks", "dead_ranks", "get_failed_ranks"):
            v = getattr(c, attr, None)
            if v is None:
                continue
            try:
                ranks = v() if callable(v) else v
            except Exception:
                ranks = []
            for r in ranks:
                d = self.devices_by_rank.get(int(r))
                if d is not None:
                    events.append(Loss(device=d))
            if events:
                break
        return events


class NvrxStragglerSource:
    """EventSource for the NVRx straggler.Detector.

    Per the NVRx StragglerReport API, `gpu_individual_perf_scores: Mapping[int,
    float]` gives a normalized score per rank (1.0 = nominal, <1.0 = slower).
    We emit `Degrade(device, alpha=score)` for ranks below `threshold`.
    """

    def __init__(
        self,
        devices_by_rank: dict[int, "Device"],
        *,
        threshold: float = 0.7,
        report_factory: Optional[Callable] = None,
    ) -> None:
        self.devices_by_rank = devices_by_rank
        self.threshold = threshold
        self._report_factory = report_factory

    def _get_report(self):
        if self._report_factory is not None:
            return self._report_factory()
        try:
            from nvidia_resiliency_ext.attribution.straggler import Detector as _Det

            return _Det.generate_report_if_interval_elapsed()
        except Exception as exc:
            log.warning(f"NvrxStragglerSource: generate_report failed ({exc})")
            return None

    def poll(self) -> Iterable["Event"]:
        from fluidft.observe.events import Degrade, HealthOK

        report = self._get_report()
        if report is None:
            return []
        scores = getattr(report, "gpu_individual_perf_scores", None)
        if not scores:
            return []
        events: list = []
        for rank, score in scores.items():
            d = self.devices_by_rank.get(int(rank))
            if d is None:
                continue
            score = float(score)
            if score < self.threshold:
                events.append(Degrade(device=d, alpha=score))
            elif score >= 0.95:
                # Fully recovered; emit HealthOK so omega resets.
                events.append(HealthOK(device=d))
        return events


# -----------------------------------------------------------------------------
# Test/mock source
# -----------------------------------------------------------------------------


@dataclass
class MockEventSource:
    """A simple EventSource backed by a list. Useful for tests + fault-injection.

    `inject(event)` queues an event; the next `poll()` drains the queue.
    """

    queued: list = field(default_factory=list)

    def inject(self, event) -> None:
        self.queued.append(event)

    def poll(self) -> Iterable["Event"]:
        out, self.queued = self.queued, []
        return out


__all__ = [
    "Detector",
    "DetectorConfig",
    "EventSource",
    "NvrxHeartbeatSource",
    "NvrxStragglerSource",
    "MockEventSource",
]
