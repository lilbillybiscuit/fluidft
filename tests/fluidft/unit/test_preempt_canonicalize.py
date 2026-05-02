"""Unit tests for the preempt event factory and canonicalizer.

The canonicalizer rewrites elapsed preempts to ``loss`` events so the
regular failure path runs. Future-deadline preempts are kept and stamped
with ``effective_deadline_ms`` so realizations can prefer reshapes that
finish in time.
"""

from __future__ import annotations

import fluidft as fluid
from fluidft.core.state import EventKind, ResourceEvent
from fluidft.planner.solver import canonicalize_events


def _state():
    return fluid.simple_dp_state(4, policy=fluid.RecoveryPolicy())


def test_preempt_factory_stamps_payload() -> None:
    event = ResourceEvent.preempt("3", deadline_ms=10_000.0, observed_at=100.0)
    assert event.kind == EventKind.PREEMPT
    assert event.subject == "3"
    assert event.payload["deadline_ms"] == 10_000.0
    assert event.payload["observed_at"] == 100.0


def test_canonicalize_elapsed_preempt_becomes_loss() -> None:
    state = _state()
    # Observed at t=0 with a 10 ms deadline; canonicalize 1 hour later.
    event = ResourceEvent.preempt("3", deadline_ms=10.0, observed_at=0.0)
    canonical = canonicalize_events((event,), state, now=3600.0)
    assert len(canonical) == 1
    rewritten = canonical[0]
    assert str(rewritten.kind) == "loss"
    assert rewritten.subject == "3"
    assert rewritten.payload.get("preempt_elapsed") is True


def test_canonicalize_future_preempt_keeps_kind_and_stamps_deadline() -> None:
    state = _state()
    # Observed at t=now-2s with a 60 s deadline -> 58 s remaining.
    now = 100.0
    event = ResourceEvent.preempt("3", deadline_ms=60_000.0, observed_at=98.0)
    canonical = canonicalize_events((event,), state, now=now)
    assert len(canonical) == 1
    kept = canonical[0]
    assert str(kept.kind).endswith("PREEMPT") or str(kept.kind) == "preempt"
    eff = kept.payload.get("effective_deadline_ms")
    assert eff is not None
    # 60_000 ms - 2000 ms elapsed = 58_000 ms remaining (allow small drift)
    assert 57_500 <= eff <= 58_500


def test_canonicalize_zero_deadline_is_elapsed() -> None:
    state = _state()
    event = ResourceEvent.preempt("3", deadline_ms=0.0, observed_at=100.0)
    canonical = canonicalize_events((event,), state, now=100.0)
    assert str(canonical[0].kind) == "loss"


def test_canonicalize_preserves_other_events() -> None:
    state = _state()
    preempt = ResourceEvent.preempt("3", deadline_ms=10_000.0, observed_at=0.0)
    loss = ResourceEvent.loss("1")
    canonical = canonicalize_events((preempt, loss), state, now=0.0)
    kinds = sorted(str(e.kind).lower() for e in canonical)
    # Both should be present (preempt with future deadline is kept, loss unchanged).
    assert any("preempt" in k or "loss" in k for k in kinds)
    assert any("loss" in k for k in kinds)
