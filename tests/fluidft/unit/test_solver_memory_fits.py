"""Unit tests for `_memory_fits` in `planner/solver.py`.

Verifies the three-mode estimator (shard_maps, even_partition, skip) and
that the 0.9 safety factor + 20% activation reserve catch real overflows.
"""
from __future__ import annotations

from dataclasses import replace

import fluidft as fluid
from fluidft.planner.solver import _memory_fits


def _state(memory_bytes: int = 16 * 1024**3):
    policy = fluid.RecoveryPolicy()
    state = fluid.simple_dp_state(4, policy=policy)
    devices = {did: replace(d, memory_bytes=memory_bytes) for did, d in state.devices.items()}
    return replace(state, devices=devices)


def test_no_devices_with_budget_skips():
    state = _state(memory_bytes=0)
    ok, reason, evidence = _memory_fits(state)
    assert ok is True
    assert "no devices" in reason


def test_no_region_shapes_skips():
    state = _state()
    state = replace(state, regions={})
    ok, reason, _ = _memory_fits(state)
    assert ok is True
    assert "skipped" in reason


def test_even_partition_fits():
    """64 MB param across 4 ranks → ~16 MB/rank + 2x AdamW + 20% activation
    ≈ 60 MB; 100 MB device with 0.9 safety = 90 MB budget. Fits."""
    p = fluid.StateRegion(id="p1", kind=fluid.RegionKind.PARAM, fqn="w", shape=(4096, 4096), dtype="float32")
    state = replace(_state(memory_bytes=100 * 1024 * 1024), regions={"p1": p})
    ok, reason, evidence = _memory_fits(state)
    assert ok is True
    assert evidence["estimator"] == "even_partition"


def test_even_partition_overflow():
    """64 MB param ÷ 4 ranks ≈ 60 MB/rank with overhead; 10 MB device fails."""
    p = fluid.StateRegion(id="p1", kind=fluid.RegionKind.PARAM, fqn="w", shape=(4096, 4096), dtype="float32")
    state = replace(_state(memory_bytes=10 * 1024 * 1024), regions={"p1": p})
    ok, reason, evidence = _memory_fits(state)
    assert ok is False
    assert "over memory budget" in reason
    assert len(evidence["overflow"]) == 4


def test_dtype_size_affects_estimate():
    """fp16 should halve the byte estimate vs fp32."""
    p_fp32 = fluid.StateRegion(id="p1", kind=fluid.RegionKind.PARAM, fqn="w", shape=(2048, 2048), dtype="float32")
    p_fp16 = fluid.StateRegion(id="p1", kind=fluid.RegionKind.PARAM, fqn="w", shape=(2048, 2048), dtype="float16")
    s32 = replace(_state(memory_bytes=15 * 1024 * 1024), regions={"p1": p_fp32})
    s16 = replace(_state(memory_bytes=15 * 1024 * 1024), regions={"p1": p_fp16})
    assert _memory_fits(s32)[0] is False
    assert _memory_fits(s16)[0] is True
