"""Unit tests for `_layout_valid` in `planner/solver.py`.

Verifies the geometric/structural certificate replaces the prior hardcoded
True with real checks: mesh device count vs shape product, replica integrity,
overlap detection, and the checkpoint-restore exemption.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

import fluidft as fluid
from fluidft.core.state import ReplicaLayout
from fluidft.planner.solver import _layout_valid
from fluidft.realization.base import TargetLayout


def _make_state():
    policy = fluid.RecoveryPolicy()
    return fluid.simple_dp_state(4, policy=policy)


def _broken_mesh_target(state):
    bad = fluid.MeshSpec(name="train", axes=(fluid.AxisSpec("dp", 4),), device_ids=("0", "1", "2"))
    bad_state = replace(
        state,
        organization=fluid.Organization(meshes={"train": bad}),
        epoch=state.epoch + 1,
    )
    return TargetLayout(id="t", action="drop_structural_unit", state=bad_state, ops=())


def test_real_recovery_passes_layout_valid():
    state = _make_state()
    decision = fluid.recover(state, fluid.ResourceEvent.degrade("1", 0.5))
    assert decision.ok
    layout_check = next(i for i in decision.plan.certificate.items if i.name == "C_LAYOUT_VALID")
    assert layout_check.ok


def test_mesh_device_count_mismatch_fails():
    state = _make_state()
    target = _broken_mesh_target(state)
    ok, reason, _ = _layout_valid(state, target)
    assert ok is False
    assert "shape" in reason and "4" in reason


def test_replica_tp_degree_mismatch_fails():
    state = _make_state()
    good_mesh = fluid.MeshSpec(name="train", axes=(fluid.AxisSpec("dp", 4),), device_ids=("0", "1", "2", "3"))
    bad_replica = ReplicaLayout(replica_id="r0", tp_degree=4, ranks=(0, 1))
    target_state = replace(
        state,
        organization=fluid.Organization(meshes={"train": good_mesh}, replicas={"r0": bad_replica}),
        epoch=state.epoch + 1,
    )
    target = TargetLayout(id="t", action="reshard", state=target_state, ops=())
    ok, reason, _ = _layout_valid(state, target)
    assert ok is False
    assert "tp_degree" in reason


def test_overlapping_replicas_fail():
    state = _make_state()
    good_mesh = fluid.MeshSpec(name="train", axes=(fluid.AxisSpec("dp", 4),), device_ids=("0", "1", "2", "3"))
    r1 = ReplicaLayout(replica_id="r0", tp_degree=2, ranks=(0, 1))
    r2 = ReplicaLayout(replica_id="r1", tp_degree=2, ranks=(1, 2))
    target_state = replace(
        state,
        organization=fluid.Organization(meshes={"train": good_mesh}, replicas={"r0": r1, "r1": r2}),
        epoch=state.epoch + 1,
    )
    target = TargetLayout(id="t", action="reshard", state=target_state, ops=())
    ok, reason, evidence = _layout_valid(state, target)
    assert ok is False
    assert "multiple replicas" in reason
    assert evidence["overlap"] == [1]


def test_checkpoint_restore_is_exempt():
    state = _make_state()
    target = _broken_mesh_target(state)
    target = replace(target, action="restore_checkpoint")
    ok, reason, _ = _layout_valid(state, target)
    assert ok is True
    assert "checkpoint" in reason


@pytest.mark.parametrize("size", [0, -1])
def test_non_positive_axis_size_fails(size):
    state = _make_state()
    bad_axis = fluid.MeshSpec(name="train", axes=(fluid.AxisSpec("dp", size),), device_ids=())
    target_state = replace(
        state,
        organization=fluid.Organization(meshes={"train": bad_axis}),
        epoch=state.epoch + 1,
    )
    target = TargetLayout(id="t", action="reshard", state=target_state, ops=())
    ok, reason, _ = _layout_valid(state, target)
    assert ok is False
