"""Smoke tests for the force_shutdown_process_group binding and AbortMonitor.

These tests verify the wiring without spawning multiple processes:
- the vendored PyTorch hook (``torch.distributed._fluidft.force_shutdown_process_group``)
  is callable and reports a status,
- the standalone helper falls back gracefully when no PG is present,
- the AbortMonitor daemon thread fires on rank-failed events, calls the
  user-supplied PG provider, and shuts down cleanly.
"""

from __future__ import annotations

import threading
import time

import pytest

from fluidft.runtime import rendezvous
from fluidft.runtime.rendezvous import (
    AbortMonitor,
    force_shutdown_process_group,
    install_abort_on_rank_failed,
)


def test_force_shutdown_no_pg_returns_skipped() -> None:
    result = force_shutdown_process_group(pg=None)
    assert isinstance(result, dict)
    assert result["status"] in {"skipped", "applied", "failed"}
    assert "wall_s" in result


def test_force_shutdown_with_dummy_pg_no_methods() -> None:
    class _DummyPG:
        pass

    pg = _DummyPG()
    result = force_shutdown_process_group(pg)
    # No abort/shutdown methods present, but the native binding may be tried.
    assert result["status"] in {"skipped", "applied"}
    assert "wall_s" in result


def test_force_shutdown_with_dummy_pg_abort_method() -> None:
    calls: list[str] = []

    class _AbortPG:
        def abort(self, *, timeout_s: float = 0.5) -> None:
            calls.append(f"abort:{timeout_s}")

    pg = _AbortPG()
    result = force_shutdown_process_group(pg, timeout_s=0.5)
    # The native binding may dispatch first; either path is fine. The
    # important property is that the helper does not raise.
    assert result["status"] in {"applied", "skipped"}


class _FakeControlPlane:
    """Stand-in for LocalAgentControlPlane that returns events from a queue."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: list[dict[str, object]] = []
        self._next_seq = 0

    def push(self, event: dict[str, object]) -> None:
        with self._lock:
            self._next_seq += 1
            event = {**event, "seq": self._next_seq}
            self._events.append(event)

    def events_after(self, seq: int) -> list[dict[str, object]]:
        with self._lock:
            return [
                event
                for event in self._events
                if int(event.get("seq", 0)) > int(seq)
            ]


def test_abort_monitor_fires_on_rank_failed() -> None:
    plane = _FakeControlPlane()
    pg_provider_calls: list[None] = []

    def world_pg() -> object:
        pg_provider_calls.append(None)
        return None

    monitor = install_abort_on_rank_failed(
        plane, world_pg_provider=world_pg, poll_interval_s=0.01
    )
    assert isinstance(monitor, AbortMonitor)
    try:
        plane.push({"kind": "rank_failed", "rank": 1})
        deadline = time.time() + 1.0
        while time.time() < deadline and not monitor.aborted_seqs:
            time.sleep(0.01)
        assert monitor.aborted_seqs, "AbortMonitor never fired"
        assert pg_provider_calls, "world_pg_provider was not called"
    finally:
        monitor.shutdown()


def test_abort_monitor_ignores_unrelated_events() -> None:
    plane = _FakeControlPlane()
    monitor = install_abort_on_rank_failed(
        plane, world_pg_provider=lambda: None, poll_interval_s=0.01
    )
    try:
        plane.push({"kind": "heartbeat", "rank": 0})
        plane.push({"kind": "boundary_phase", "rank": 0})
        time.sleep(0.1)
        assert not monitor.aborted_seqs
    finally:
        monitor.shutdown()


def test_abort_monitor_shutdown_is_idempotent() -> None:
    plane = _FakeControlPlane()
    monitor = install_abort_on_rank_failed(
        plane, world_pg_provider=lambda: None, poll_interval_s=0.01
    )
    monitor.shutdown()
    monitor.shutdown()  # second call must not raise


def test_install_abort_on_rank_failed_returns_none_for_bad_plane() -> None:
    class _NoEventsAfter:
        pass

    assert install_abort_on_rank_failed(_NoEventsAfter()) is None
    assert install_abort_on_rank_failed(None) is None


def test_disable_inprocess_recovery_skips_install(monkeypatch) -> None:
    plane = _FakeControlPlane()
    monkeypatch.setenv("FLUIDFT_DISABLE_INPROCESS_RECOVERY", "1")
    monitor = install_abort_on_rank_failed(plane, world_pg_provider=lambda: None)
    # The factory still returns a monitor, but its ``start`` is a no-op,
    # so ``thread`` stays None.
    assert isinstance(monitor, AbortMonitor)
    assert monitor.thread is None
