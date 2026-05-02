"""Unit tests for the 13 IR-op handlers added to `runtime/executor.py`.

Covers: QUIESCE, MARK_FAILED, MARK_DEGRADED, LEASE_DEVICES, ADMIT_UNIT,
HOLD_SPARE, REBIND_REGION, COPY_REGION, REPARTITION_REGION,
WAIT_CHECKPOINT_COMMIT, ABORT_BOUNDARY, RESTORE_BOUNDARY, FAIL_CLOSED.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import pytest

import fluidft as fluid
from fluidft.core.state import (
    BoundarySnapshot,
    Degraded,
    DeviceState,
    OwnershipTable,
    StorageRef,
)


@dataclass
class FakeSession:
    state: Any
    epoch: int = 0
    global_step: int = 0
    _objects: dict = field(default_factory=dict)
    _boundaries: list = field(default_factory=list)
    _checkpoint_manager: Any = None
    _rebuild_callback: Any = None

    def apply_fluid_state(self, fluid_state):
        if not fluid_state:
            return
        self.epoch = int(fluid_state.get("epoch", self.epoch))
        self.global_step = int(fluid_state.get("global_step", self.global_step))


@pytest.fixture
def sess():
    state = fluid.simple_dp_state(4, policy=fluid.RecoveryPolicy())
    return FakeSession(state=state)


@pytest.fixture
def executor(sess):
    return fluid.RecoveryPlanExecutor(session=sess)


# --- MARK_FAILED / MARK_DEGRADED ----------------------------------------------

def test_mark_failed_mutates_device_state(sess, executor):
    op = fluid.TransitionIROp("mf", fluid.OpKind.MARK_FAILED, {"device_ids": ["1"]})
    out = executor._dispatch(op)
    assert out.status == "applied"
    assert sess.state.devices["1"].state is DeviceState.FAILED


def test_mark_degraded_records_alpha_and_reason(sess, executor):
    op = fluid.TransitionIROp(
        "md", fluid.OpKind.MARK_DEGRADED,
        {"device_ids": ["2"], "alpha": 0.3, "reason": "slow"},
    )
    out = executor._dispatch(op)
    assert out.status == "applied"
    d = sess.state.devices["2"]
    assert d.state is DeviceState.DEGRADED
    assert d.degraded.alpha == 0.3
    assert d.degraded.reason == "slow"


# --- LEASE_DEVICES / ADMIT_UNIT / HOLD_SPARE ----------------------------------

def test_lease_devices_records_and_activates(sess, executor):
    out = executor._dispatch(fluid.TransitionIROp("ld", fluid.OpKind.LEASE_DEVICES, {"device_ids": ["3"]}))
    assert out.status == "applied"
    assert sess._objects["leased_devices"] == ["3"]
    assert sess.state.devices["3"].state is DeviceState.ACTIVE


def test_admit_unit_promotes_to_active(sess, executor):
    sess.state = replace(sess.state, devices={
        **sess.state.devices,
        "3": replace(sess.state.devices["3"], state=DeviceState.SPARE),
    })
    out = executor._dispatch(fluid.TransitionIROp("au", fluid.OpKind.ADMIT_UNIT, {"device_ids": ["3"], "epoch": 1}))
    assert out.status == "applied"
    assert sess.state.devices["3"].state is DeviceState.ACTIVE
    assert sess._objects["admitted_units"] == [{"device_ids": ["3"], "epoch": 1}]


def test_hold_spare_marks_devices_spare(sess, executor):
    out = executor._dispatch(fluid.TransitionIROp("hs", fluid.OpKind.HOLD_SPARE, {"device_ids": ["3"]}))
    assert out.status == "applied"
    assert sess.state.devices["3"].state is DeviceState.SPARE
    assert sess._objects["held_spares"] == ["3"]


# --- REBIND_REGION ------------------------------------------------------------

def test_rebind_region_drops_removed_owners(sess, executor):
    sess.state = replace(
        sess.state,
        ownership=OwnershipTable(owners={
            "p1": {
                StorageRef(kind="device", location="r0", rank=0, device_id="0"),
                StorageRef(kind="device", location="r1", rank=1, device_id="1"),
            },
        }),
    )
    out = executor._dispatch(fluid.TransitionIROp("rb", fluid.OpKind.REBIND_REGION, {"remove_owners": ["1"]}))
    assert out.status == "applied"
    remaining = sess.state.ownership.owners["p1"]
    assert len(remaining) == 1
    assert next(iter(remaining)).device_id == "0"


def test_rebind_region_replaces_ranks(sess, executor):
    sess.state = replace(
        sess.state,
        ownership=OwnershipTable(owners={
            "p1": {StorageRef(kind="device", location="r1", rank=1, device_id="1")},
        }),
    )
    out = executor._dispatch(fluid.TransitionIROp(
        "rb", fluid.OpKind.REBIND_REGION,
        {"replace_ranks": {1: 5}},
    ))
    assert out.status == "applied"
    remaining = list(sess.state.ownership.owners["p1"])
    assert remaining[0].rank == 5


# --- COPY_REGION / REPARTITION_REGION (no backend) ----------------------------
# These two tests exercise the lenient handler path explicitly: with
# ``strict_handlers=False`` (opt-in since the new strict default landed),
# transfer ops without a backend installer record-and-skip rather than
# raising. The corresponding strict-mode behavior is covered by
# ``test_copy_region_strict_raises_without_backend`` and
# ``test_repartition_region_strict_raises_without_backend`` below.

def _lenient_executor(sess):
    return fluid.RecoveryPlanExecutor(session=sess, strict_handlers=False)


def test_copy_region_records_without_backend(sess):
    executor = _lenient_executor(sess)
    out = executor._dispatch(fluid.TransitionIROp("cr", fluid.OpKind.COPY_REGION, {"region": "p1"}))
    assert out.status == "recorded"
    assert "no backend" in out.detail["reason"]


def test_repartition_region_records_without_backend(sess):
    executor = _lenient_executor(sess)
    out = executor._dispatch(fluid.TransitionIROp("rp", fluid.OpKind.REPARTITION_REGION, {"region": "p1"}))
    assert out.status == "recorded"


# --- strict_handlers: silent-no-op handlers must fail loud --------------------

def _make_strict_executor():
    state = fluid.simple_dp_state(2, policy=fluid.RecoveryPolicy())
    return fluid.RecoveryPlanExecutor(session=FakeSession(state=state), strict_handlers=True)


def test_strict_copy_region_raises_without_backend():
    executor = _make_strict_executor()
    with pytest.raises(RuntimeError, match="copy_region requires a backend"):
        executor._dispatch(fluid.TransitionIROp("cr", fluid.OpKind.COPY_REGION, {}))


def test_strict_copy_shard_from_peer_raises_without_backend():
    executor = _make_strict_executor()
    with pytest.raises(RuntimeError, match="copy_shard_from_peer requires a backend"):
        executor._dispatch(fluid.TransitionIROp("cs", fluid.OpKind.COPY_SHARD_FROM_PEER, {}))


def test_strict_repartition_region_raises_without_backend():
    executor = _make_strict_executor()
    with pytest.raises(RuntimeError, match="repartition_region requires a backend"):
        executor._dispatch(fluid.TransitionIROp("rp", fluid.OpKind.REPARTITION_REGION, {}))


def test_strict_handlers_pass_when_backend_installed():
    """With a backend that exposes copy_region, strict_handlers does not raise."""
    state = fluid.simple_dp_state(2, policy=fluid.RecoveryPolicy())

    class FakeBackend:
        def copy_region(self, **kwargs):
            return {"status": "applied", "bytes": 1024}

    executor = fluid.RecoveryPlanExecutor(
        session=FakeSession(state=state), backend=FakeBackend(), strict_handlers=True
    )
    out = executor._dispatch(fluid.TransitionIROp("cr", fluid.OpKind.COPY_REGION, {}))
    assert out.status == "applied"
    assert out.detail["bytes"] == 1024


# --- WAIT_CHECKPOINT_COMMIT ---------------------------------------------------

def test_wait_checkpoint_commit_skipped_without_manager(executor):
    op = fluid.TransitionIROp(
        "wc", fluid.OpKind.WAIT_CHECKPOINT_COMMIT,
        {"timeout_s": 0.1, "poll_s": 0.05, "required": False},
    )
    out = executor._dispatch(op)
    assert out.status == "skipped"


def test_wait_checkpoint_commit_required_without_manager_raises(executor):
    op = fluid.TransitionIROp(
        "wc", fluid.OpKind.WAIT_CHECKPOINT_COMMIT,
        {"timeout_s": 0.1, "required": True},
    )
    with pytest.raises(RuntimeError, match="no checkpoint manager"):
        executor._dispatch(op)


def test_wait_checkpoint_commit_returns_latest(sess, executor):
    @dataclass
    class CP:
        id: str = "ckpt-42"
        step: int = 100

    class Mgr:
        def latest_committed(self):
            return CP()

    sess._checkpoint_manager = Mgr()
    op = fluid.TransitionIROp("wc", fluid.OpKind.WAIT_CHECKPOINT_COMMIT, {"timeout_s": 1.0})
    out = executor._dispatch(op)
    assert out.status == "applied"
    assert out.detail["checkpoint_id"] == "ckpt-42"
    assert out.detail["step"] == 100


# --- ABORT_BOUNDARY / RESTORE_BOUNDARY ----------------------------------------

def test_abort_boundary_pops_top(sess, executor):
    sess._boundaries = [BoundarySnapshot(id="b1", epoch=0, global_step=10)]
    out = executor._dispatch(fluid.TransitionIROp("ab", fluid.OpKind.ABORT_BOUNDARY, {}))
    assert out.status == "applied"
    assert out.detail["aborted_boundary"] == "b1"
    assert sess._boundaries == []


def test_abort_boundary_skips_when_empty(sess, executor):
    sess._boundaries = []
    out = executor._dispatch(fluid.TransitionIROp("ab", fluid.OpKind.ABORT_BOUNDARY, {}))
    assert out.status == "skipped"


def test_restore_boundary_applies_state(sess, executor):
    sess._boundaries = [BoundarySnapshot(id="b1", epoch=2, global_step=42)]
    sess.epoch = 0
    sess.global_step = 0
    out = executor._dispatch(fluid.TransitionIROp("rs", fluid.OpKind.RESTORE_BOUNDARY, {"snapshot_id": "b1"}))
    assert out.status == "applied"
    assert sess.epoch == 2
    assert sess.global_step == 42


# --- QUIESCE ------------------------------------------------------------------

def test_quiesce_skipped_without_distributed(executor):
    out = executor._dispatch(fluid.TransitionIROp("q", fluid.OpKind.QUIESCE, {}))
    assert out.status == "skipped"
    # Either torch not installed, or process group not initialized — both fine.
    assert "torch.distributed" in out.detail["reason"] or "process group" in out.detail["reason"]


# --- FAIL_CLOSED --------------------------------------------------------------

def test_fail_closed_raises(executor):
    op = fluid.TransitionIROp("fc", fluid.OpKind.FAIL_CLOSED, {"reason": "no certified candidate"})
    with pytest.raises(RuntimeError, match="fail_closed"):
        executor._dispatch(op)
