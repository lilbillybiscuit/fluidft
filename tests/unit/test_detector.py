"""Detector + EventSource unit tests (no NVRx required, no GPU)."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

import fluidft as flft


def _make_session():
    devices = [
        flft.Device(id=i, type="cuda", mem=16e9, flops=8e12, node_id=0) for i in range(2)
    ]
    mesh = flft.TypedDeviceMesh(
        devices=devices,
        axes=[flft.Axis(name="dp", size=2, type=flft.Replicated())],
    )
    layout = flft.Layout(mesh=mesh)
    state = flft.TrainingState(devices=devices, mesh=mesh, tensors=[], layout=layout)
    sess = flft.Session(state=state, policy=flft.Policy.default())
    return sess, devices


# ----------------------------------------------------------------------------
# MockEventSource + Detector tick semantics
# ----------------------------------------------------------------------------


def test_mock_source_polls_and_clears():
    sess, devices = _make_session()
    src = flft.MockEventSource()
    src.inject(flft.Loss(device=devices[0]))
    src.inject(flft.Degrade(device=devices[1], alpha=0.4))
    det = flft.Detector(sess, sources=[src])
    n = det.tick()
    assert n == 2
    # Queue must be drained.
    assert det.tick() == 0


def test_detector_thread_lifecycle():
    """Smoke test the start()/stop() polling thread."""
    sess, devices = _make_session()
    src = flft.MockEventSource()
    cfg = flft.DetectorConfig(poll_interval_s=0.01)
    det = flft.Detector(sess, sources=[src], config=cfg)
    det.start()
    src.inject(flft.Loss(device=devices[0]))
    time.sleep(0.05)
    det.stop()
    # The injected event should have been picked up.
    assert src.queued == []


# ----------------------------------------------------------------------------
# NvrxHeartbeatSource: mock the client_factory
# ----------------------------------------------------------------------------


class _FakeNvrxClient:
    """Stand-in for NVRx's RankMonitorClient. Exposes get_dead_ranks()."""

    def __init__(self):
        self._dead: list[int] = []
        self.heartbeats = 0

    def init_workload_monitoring(self):
        pass

    def shutdown_workload_monitoring(self):
        pass

    def send_heartbeat(self):
        self.heartbeats += 1

    def get_dead_ranks(self):
        return list(self._dead)

    def kill(self, rank: int) -> None:
        self._dead.append(rank)


def test_heartbeat_source_emits_loss_for_dead_ranks():
    sess, devices = _make_session()
    fake = _FakeNvrxClient()
    src = flft.NvrxHeartbeatSource(
        devices_by_rank={d.id: d for d in devices},
        client_factory=lambda: fake,
    )
    det = flft.Detector(sess, sources=[src])
    # Initially nothing dead.
    assert det.tick() == 0
    # Kill rank 1.
    fake.kill(1)
    captured: list = []

    # Replace deliver to capture events instead of running the planner.
    def _capture(ev):
        captured.append(ev)

    sess.deliver = _capture  # type: ignore[assignment]
    n = det.tick()
    assert n == 1
    assert len(captured) == 1
    assert isinstance(captured[0], flft.Loss)
    assert captured[0].device.id == 1


def test_heartbeat_source_no_op_without_client():
    sess, devices = _make_session()
    src = flft.NvrxHeartbeatSource(
        devices_by_rank={d.id: d for d in devices},
        client_factory=lambda: None,  # simulate NVRx unavailable
    )
    det = flft.Detector(sess, sources=[src])
    assert det.tick() == 0


# ----------------------------------------------------------------------------
# NvrxStragglerSource: mock the report_factory
# ----------------------------------------------------------------------------


def _make_report(scores: dict[int, float]):
    return SimpleNamespace(
        gpu_individual_perf_scores=scores,
        gpu_relative_perf_scores={},
        section_individual_perf_scores={},
        section_relative_perf_scores={},
    )


def test_straggler_source_emits_degrade_below_threshold():
    sess, devices = _make_session()
    # Rank 0 in nominal range (above HealthOK threshold), rank 1 degraded.
    report_holder = {"r": _make_report({0: 0.85, 1: 0.5})}
    src = flft.NvrxStragglerSource(
        devices_by_rank={d.id: d for d in devices},
        threshold=0.7,
        report_factory=lambda: report_holder["r"],
    )
    det = flft.Detector(sess, sources=[src])
    captured: list = []
    sess.deliver = lambda ev: captured.append(ev)  # type: ignore[assignment]
    det.tick()
    # 0.85 is in the dead band [0.7, 0.95) so no event; 0.5 -> Degrade
    assert len(captured) == 1
    assert isinstance(captured[0], flft.Degrade)
    assert captured[0].device.id == 1
    assert captured[0].alpha == pytest.approx(0.5)


def test_straggler_source_emits_health_ok_when_recovered():
    sess, devices = _make_session()
    report_holder = {"r": _make_report({0: 0.99, 1: 0.6})}
    src = flft.NvrxStragglerSource(
        devices_by_rank={d.id: d for d in devices},
        threshold=0.7,
        report_factory=lambda: report_holder["r"],
    )
    det = flft.Detector(sess, sources=[src])
    captured: list = []
    sess.deliver = lambda ev: captured.append(ev)  # type: ignore[assignment]
    det.tick()
    # rank 0 (0.99) -> HealthOK, rank 1 (0.6) -> Degrade
    kinds = sorted(type(e).__name__ for e in captured)
    assert kinds == ["Degrade", "HealthOK"]


def test_straggler_source_no_report_no_events():
    sess, devices = _make_session()
    src = flft.NvrxStragglerSource(
        devices_by_rank={d.id: d for d in devices},
        report_factory=lambda: None,
    )
    det = flft.Detector(sess, sources=[src])
    assert det.tick() == 0


# ----------------------------------------------------------------------------
# Multiple sources composed
# ----------------------------------------------------------------------------


def test_detector_aggregates_multiple_sources():
    sess, devices = _make_session()
    a = flft.MockEventSource()
    b = flft.MockEventSource()
    a.inject(flft.Loss(device=devices[0]))
    b.inject(flft.Degrade(device=devices[1], alpha=0.5))
    det = flft.Detector(sess, sources=[a, b])
    captured: list = []
    sess.deliver = lambda ev: captured.append(ev)  # type: ignore[assignment]
    n = det.tick()
    assert n == 2
    assert len(captured) == 2
    assert {type(e).__name__ for e in captured} == {"Loss", "Degrade"}
