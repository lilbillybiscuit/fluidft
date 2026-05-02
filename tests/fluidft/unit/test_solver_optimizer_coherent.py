"""Unit tests for `_optimizer_coherent` in `planner/solver.py`.

Verifies the placement-aware check: per-PARAM fqn lookup in OPTIMIZER regions
plus shape compatibility, with a presence-only fallback when fqns are absent.
"""
from __future__ import annotations

from dataclasses import replace

import fluidft as fluid
from fluidft.planner.solver import _optimizer_coherent


def _empty_state():
    policy = fluid.RecoveryPolicy()
    state = fluid.simple_dp_state(4, policy=policy)
    return replace(state, regions={})


def test_no_regions_is_coherent():
    assert _optimizer_coherent(_empty_state()) is True


def test_params_without_optimizer_is_incoherent():
    state = replace(
        _empty_state(),
        regions={"p1": fluid.StateRegion(id="p1", kind=fluid.RegionKind.PARAM, fqn="layers.0.w", shape=(4, 4))},
    )
    assert _optimizer_coherent(state) is False


def test_matching_fqn_and_shape_is_coherent():
    p = fluid.StateRegion(id="p1", kind=fluid.RegionKind.PARAM, fqn="layers.0.w", shape=(4, 4))
    o = fluid.StateRegion(id="o1", kind=fluid.RegionKind.OPTIMIZER, fqn="exp_avg.layers.0.w", shape=(4, 4))
    state = replace(_empty_state(), regions={"p1": p, "o1": o})
    assert _optimizer_coherent(state) is True


def test_fqn_mismatch_is_incoherent():
    p = fluid.StateRegion(id="p1", kind=fluid.RegionKind.PARAM, fqn="layers.0.w", shape=(4, 4))
    o = fluid.StateRegion(id="o1", kind=fluid.RegionKind.OPTIMIZER, fqn="exp_avg.layers.99.w", shape=(4, 4))
    state = replace(_empty_state(), regions={"p1": p, "o1": o})
    assert _optimizer_coherent(state) is False


def test_shape_mismatch_is_incoherent():
    p = fluid.StateRegion(id="p1", kind=fluid.RegionKind.PARAM, fqn="layers.0.w", shape=(4, 4))
    o_bad = fluid.StateRegion(id="o1", kind=fluid.RegionKind.OPTIMIZER, fqn="exp_avg.layers.0.w", shape=(2, 2))
    state = replace(_empty_state(), regions={"p1": p, "o1": o_bad})
    assert _optimizer_coherent(state) is False


def test_fqn_absent_falls_back_to_presence():
    p = fluid.StateRegion(id="p1", kind=fluid.RegionKind.PARAM, fqn=None, shape=None)
    o = fluid.StateRegion(id="o1", kind=fluid.RegionKind.OPTIMIZER, fqn=None, shape=None)
    state = replace(_empty_state(), regions={"p1": p, "o1": o})
    assert _optimizer_coherent(state) is True


def test_fqn_absent_param_with_no_optimizer_still_fails():
    p = fluid.StateRegion(id="p1", kind=fluid.RegionKind.PARAM, fqn=None, shape=None)
    state = replace(_empty_state(), regions={"p1": p})
    assert _optimizer_coherent(state) is False
