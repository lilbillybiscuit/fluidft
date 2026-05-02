"""Unit tests for `canonicalize_events` in `planner/solver.py`.

Covers degrade-window merging (median alpha) and node-loss collapsing.
"""
from __future__ import annotations

import fluidft as fluid
from fluidft.planner.solver import canonicalize_events


def _state():
    return fluid.simple_dp_state(4, policy=fluid.RecoveryPolicy())


def test_three_degrades_collapse_to_one_with_median_alpha():
    state = _state()
    e1 = fluid.ResourceEvent(id="d:1:t1", kind="degrade", subject="1", payload={"alpha": 0.4}, epoch_seen=state.epoch)
    e2 = fluid.ResourceEvent(id="d:1:t2", kind="degrade", subject="1", payload={"alpha": 0.6}, epoch_seen=state.epoch)
    e3 = fluid.ResourceEvent(id="d:1:t3", kind="degrade", subject="1", payload={"alpha": 0.5}, epoch_seen=state.epoch)
    out = canonicalize_events((e1, e2, e3), state)
    assert len(out) == 1
    merged = out[0]
    assert merged.payload["alpha"] == 0.5
    assert merged.payload["samples"] == 3
    assert sorted(merged.payload["merged_from"]) == ["d:1:t1", "d:1:t2", "d:1:t3"]


def test_single_degrade_is_unchanged():
    state = _state()
    e = fluid.ResourceEvent(id="d:1", kind="degrade", subject="1", payload={"alpha": 0.5}, epoch_seen=state.epoch)
    out = canonicalize_events((e,), state)
    assert len(out) == 1
    assert out[0].id == "d:1"
    assert "merged_from" not in out[0].payload


def test_cross_subject_degrades_not_merged():
    state = _state()
    e1 = fluid.ResourceEvent(id="d:1", kind="degrade", subject="1", payload={"alpha": 0.4}, epoch_seen=state.epoch)
    e2 = fluid.ResourceEvent(id="d:2", kind="degrade", subject="2", payload={"alpha": 0.3}, epoch_seen=state.epoch)
    out = canonicalize_events((e1, e2), state)
    assert len(out) == 2
    assert sorted(o.id for o in out) == ["d:1", "d:2"]


def test_even_count_uses_average_for_median():
    state = _state()
    alphas = [0.2, 0.4, 0.6, 0.8]
    events = tuple(
        fluid.ResourceEvent(id=f"d:1:t{i}", kind="degrade", subject="1", payload={"alpha": a}, epoch_seen=state.epoch)
        for i, a in enumerate(alphas)
    )
    out = canonicalize_events(events, state)
    assert len(out) == 1
    # median of 4 values: average of middle two = (0.4 + 0.6) / 2 = 0.5
    assert out[0].payload["alpha"] == 0.5


def test_node_loss_merging_still_works():
    """Pre-existing node-loss collapsing must not regress."""
    state = _state()
    # All 4 devices on the same node (default for simple_dp_state).
    losses = tuple(fluid.ResourceEvent.loss(str(i)) for i in range(4))
    out = canonicalize_events(losses, state)
    # All 4 single-device losses should collapse to one node_loss.
    node_loss_events = [e for e in out if str(e.kind) == "node_loss"]
    assert len(node_loss_events) == 1
