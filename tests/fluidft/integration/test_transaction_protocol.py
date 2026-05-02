"""Integration tests for the design §13 transactional discipline.

Covers:
1. StagingArea: stage/commit/abort symmetry, multi-op interleaving.
2. Compensating-op execution on executor abort: ops in reverse, no-op when
   no compensating_op set, best-effort failure handling.
3. Coordinator quorum gating: opt-in via expected_world_size, NACK forces
   ABORTED, single-rank backward compat preserved.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import pytest

import fluidft as fluid
from fluidft.runtime.coordinator import Coordinator
from fluidft.runtime.staging import StagedEntry, StagingArea


# --- StagingArea --------------------------------------------------------------

def test_staging_stage_commit_releases_entries():
    s = StagingArea()
    s.stage("op1", "leased", [3])
    assert s.has_staged("op1")
    released = s.commit("op1")
    assert [e.key for e in released] == ["leased"]
    assert not s.has_staged("op1")


def test_staging_stage_abort_discards():
    s = StagingArea()
    s.stage("op1", "leased", [3])
    discarded = s.abort("op1")
    assert [e.key for e in discarded] == ["leased"]
    assert not s.has_staged("op1")
    # commit after abort is a no-op
    assert s.commit("op1") == []


def test_staging_multi_op_isolation():
    s = StagingArea()
    s.stage("op1", "k", "v1")
    s.stage("op2", "k", "v2")
    assert s.get_staged("op1", "k") == "v1"
    assert s.get_staged("op2", "k") == "v2"
    s.abort("op1")
    assert s.get_staged("op1", "k") is None
    assert s.get_staged("op2", "k") == "v2"


def test_staging_abort_all():
    s = StagingArea()
    s.stage("a", "k", 1)
    s.stage("b", "k", 2)
    discarded = s.abort_all()
    assert len(discarded) == 2
    assert len(s) == 0


# --- Compensating-op execution on abort ---------------------------------------

@dataclass
class FakeSession:
    state: Any
    epoch: int = 0
    global_step: int = 0
    _objects: dict = field(default_factory=dict)
    _boundaries: list = field(default_factory=list)
    _checkpoint_manager: Any = None
    _rebuild_callback: Any = None

    def apply_fluid_state(self, fs):
        if fs:
            self.epoch = int(fs.get("epoch", self.epoch))


def _executor():
    state = fluid.simple_dp_state(2, policy=fluid.RecoveryPolicy())
    return fluid.RecoveryPlanExecutor(session=FakeSession(state=state))


def test_compensating_op_runs_on_abort():
    """Build a plan whose second op raises; verify the first op's
    compensating_op is executed in reverse."""
    inverse = fluid.TransitionIROp("inv", fluid.OpKind.HOLD_SPARE, {"device_ids": ["3"]})
    forward = fluid.TransitionIROp(
        "lease", fluid.OpKind.LEASE_DEVICES, {"device_ids": ["3"]},
        compensating_op=inverse,
    )
    failing = fluid.TransitionIROp("fail", fluid.OpKind.FAIL_CLOSED, {"reason": "test"})

    plan = fluid.RecoveryPlan(
        id="test-abort",
        action="x",
        target_state=fluid.simple_dp_state(2, policy=fluid.RecoveryPolicy()),
        ops=(forward, failing),
        certificate=fluid.Certificate(),
        cost=fluid.CostEstimate({}, 0.0),
    )

    ex = _executor()
    with pytest.raises(RuntimeError, match="fail_closed"):
        ex.execute(plan)
    record = ex.records[-1]
    assert len(record.compensations) == 1
    assert record.compensations[0].kind == fluid.OpKind.HOLD_SPARE.value


def test_no_compensation_when_compensating_op_absent():
    forward = fluid.TransitionIROp("op1", fluid.OpKind.LEASE_DEVICES, {"device_ids": ["3"]})
    failing = fluid.TransitionIROp("fail", fluid.OpKind.FAIL_CLOSED, {"reason": "test"})
    plan = fluid.RecoveryPlan(
        id="test-no-comp",
        action="x",
        target_state=fluid.simple_dp_state(2, policy=fluid.RecoveryPolicy()),
        ops=(forward, failing),
        certificate=fluid.Certificate(),
        cost=fluid.CostEstimate({}, 0.0),
    )
    ex = _executor()
    with pytest.raises(RuntimeError):
        ex.execute(plan)
    assert ex.records[-1].compensations == []


def test_compensating_ops_run_in_reverse_order():
    inv1 = fluid.TransitionIROp("inv1", fluid.OpKind.HOLD_SPARE, {"device_ids": ["1"]})
    inv2 = fluid.TransitionIROp("inv2", fluid.OpKind.HOLD_SPARE, {"device_ids": ["2"]})
    op1 = fluid.TransitionIROp("op1", fluid.OpKind.LEASE_DEVICES, {"device_ids": ["1"]}, compensating_op=inv1)
    op2 = fluid.TransitionIROp("op2", fluid.OpKind.LEASE_DEVICES, {"device_ids": ["2"]}, compensating_op=inv2)
    failing = fluid.TransitionIROp("fail", fluid.OpKind.FAIL_CLOSED, {"reason": "boom"})
    plan = fluid.RecoveryPlan(
        id="reverse",
        action="x",
        target_state=fluid.simple_dp_state(2, policy=fluid.RecoveryPolicy()),
        ops=(op1, op2, failing),
        certificate=fluid.Certificate(),
        cost=fluid.CostEstimate({}, 0.0),
    )
    ex = _executor()
    with pytest.raises(RuntimeError):
        ex.execute(plan)
    comp_ids = [c.id for c in ex.records[-1].compensations]
    # Reverse order: op2's inverse first, then op1's
    assert comp_ids == ["inv2", "inv1"]


# --- Coordinator quorum -------------------------------------------------------

def test_coordinator_single_rank_default_preserves_immediate_transition():
    """Backward compat: without expected_world_size, one ACK transitions
    state immediately (matches existing test_coordinator_cli behavior)."""
    c = Coordinator()
    c.register({"job_id": "j"})
    plan = c.plan_lifecycle("j", "p1", "prepare", {"rank": 0})
    assert plan["state"] == "prepared"


def test_coordinator_quorum_holds_until_all_acks():
    c = Coordinator()
    c.register({"job_id": "j"})
    # First ACK with expected_world_size=2 — should NOT transition.
    plan = c.plan_lifecycle("j", "p2", "prepare", {"rank": 0, "expected_world_size": 2})
    assert plan["state"] == "draft"
    assert plan["awaiting_quorum"]["prepare"] == {"acks": 1, "expected": 2}
    # Second ACK — quorum reached, transitions.
    plan = c.plan_lifecycle("j", "p2", "prepare", {"rank": 1})
    assert plan["state"] == "prepared"


def test_coordinator_nack_forces_abort():
    c = Coordinator()
    c.register({"job_id": "j"})
    # Quorum=2 but rank 1 NACKs → immediate abort.
    plan = c.plan_lifecycle("j", "p3", "prepare", {"rank": 0, "expected_world_size": 2})
    assert plan["state"] == "draft"
    plan = c.plan_lifecycle("j", "p3", "prepare", {"rank": 1, "ack": False, "reason": "validation_failed"})
    assert plan["state"] == "aborted"
    assert plan["nacks"]["prepare"] == ["1"]
    assert plan["nack_reasons"][0]["reason"] == "validation_failed"


def test_coordinator_quorum_full_lifecycle():
    """Walk prepare → stage → commit with quorum=2."""
    c = Coordinator()
    c.register({"job_id": "j"})
    for action in ("prepare", "stage", "commit"):
        # First rank ACKs; state should not advance yet
        first = c.plan_lifecycle("j", "p4", action, {"rank": 0, "expected_world_size": 2})
        assert action in first.get("awaiting_quorum", {}) or first["state"] == "committed"
        # Second rank ACKs; state advances
        second = c.plan_lifecycle("j", "p4", action, {"rank": 1})
        if action != "commit":
            assert second["state"] == {"prepare": "prepared", "stage": "staged"}[action]
    assert second["state"] == "committed"


# --- End-to-end: realization + executor + abort path with real ops -----------

def test_dp_drop_destructive_ops_have_compensating_op_populated():
    """Verify that real DataParallel candidates for a loss event now ship
    populated compensating_op fields on their destructive ops."""
    state = fluid.simple_dp_state(4, policy=fluid.RecoveryPolicy())
    decision = fluid.recover(state, fluid.ResourceEvent.loss("1"))
    candidates = list(decision.candidates) + list(decision.rejected)
    drop_candidate = next((c for c in candidates if "drop_structural_unit" in c.id), None)
    if drop_candidate is None:
        pytest.skip("drop_structural_unit not produced for this scenario")
    destructive_with_comp = [
        op for op in drop_candidate.ops
        if getattr(op, "destructive", False) and op.compensating_op is not None
    ]
    assert destructive_with_comp, "no destructive op carries a compensating_op"


# --- StagingArea: real rollback of session._objects on abort ----------------

def _abort_after(forward_ops):
    """Build a plan from `forward_ops` followed by a FAIL_CLOSED that triggers
    abort, run it, and return the executor (caller inspects session._objects)."""
    fail = fluid.TransitionIROp("fail", fluid.OpKind.FAIL_CLOSED, {"reason": "boom"})
    plan = fluid.RecoveryPlan(
        id="rollback-test",
        action="x",
        target_state=fluid.simple_dp_state(2, policy=fluid.RecoveryPolicy()),
        ops=tuple(forward_ops) + (fail,),
        certificate=fluid.Certificate(),
        cost=fluid.CostEstimate({}, 0.0),
    )
    ex = _executor()
    with pytest.raises(RuntimeError):
        ex.execute(plan)
    return ex


@pytest.mark.parametrize("key,op_kind,inputs,expected_after_apply", [
    ("leased_devices", fluid.OpKind.LEASE_DEVICES, {"device_ids": ["3"]}, ["3"]),
    ("leased_spares", fluid.OpKind.LEASE_SPARE, {"spare_ranks": [3]}, [3]),
    ("admitted_units", fluid.OpKind.ADMIT_UNIT, {"device_ids": ["3"], "epoch": 1},
     [{"device_ids": ["3"], "epoch": 1}]),
    ("held_spares", fluid.OpKind.HOLD_SPARE, {"device_ids": ["3"]}, ["3"]),
    ("per_replica_tp_groups", fluid.OpKind.BUILD_PER_REPLICA_TP_GROUP,
     {"group_specs": [{"id": "g0"}]}, [{"id": "g0"}]),
    ("logical_reducer_config", fluid.OpKind.INSTALL_LOGICAL_REDUCER,
     {"strategy": "ring"}, {"strategy": "ring"}),
])
def test_abort_restores_objects_to_prior_value(key, op_kind, inputs, expected_after_apply):
    """For each staged key, abort must restore the prior value (None / absent)."""
    forward = fluid.TransitionIROp(f"f-{key}", op_kind, inputs)
    ex = _abort_after([forward])
    # Key was absent before; after abort it should be popped, not lingering.
    assert key not in ex.session._objects, (
        f"abort did not restore {key}: still present as {ex.session._objects.get(key)!r}"
    )


def test_abort_restores_chained_mutations_in_reverse():
    """Two LEASE_DEVICES ops on the same key, then abort: prior values unwind
    in reverse so the live store ends empty."""
    op1 = fluid.TransitionIROp("op1", fluid.OpKind.LEASE_DEVICES, {"device_ids": ["3"]})
    op2 = fluid.TransitionIROp("op2", fluid.OpKind.LEASE_DEVICES, {"device_ids": ["4"]})
    ex = _abort_after([op1, op2])
    assert "leased_devices" not in ex.session._objects


def test_abort_preserves_pre_existing_values():
    """If session._objects[key] already has a value before the plan starts,
    abort must restore exactly that value (not pop the key)."""
    ex = _executor()
    ex.session._objects["leased_devices"] = ["pre-existing"]
    forward = fluid.TransitionIROp("f", fluid.OpKind.LEASE_DEVICES, {"device_ids": ["3"]})
    fail = fluid.TransitionIROp("fail", fluid.OpKind.FAIL_CLOSED, {"reason": "boom"})
    plan = fluid.RecoveryPlan(
        id="rollback-preserve",
        action="x",
        target_state=fluid.simple_dp_state(2, policy=fluid.RecoveryPolicy()),
        ops=(forward, fail),
        certificate=fluid.Certificate(),
        cost=fluid.CostEstimate({}, 0.0),
    )
    with pytest.raises(RuntimeError):
        ex.execute(plan)
    assert ex.session._objects["leased_devices"] == ["pre-existing"]


# --- validate_op pre-ACK hook ----------------------------------------------

def test_validate_op_rejects_lease_devices_with_empty_list():
    ex = _executor()
    op = fluid.TransitionIROp("f", fluid.OpKind.LEASE_DEVICES, {"device_ids": []})
    ok, reason = ex.validate_op(op)
    assert ok is False
    assert "empty device list" in reason


def test_validate_op_rejects_load_checkpoint_without_manager_or_path():
    ex = _executor()
    # FakeSession._checkpoint_manager defaults to None; no backend either.
    op = fluid.TransitionIROp(
        "f", fluid.OpKind.LOAD_CHECKPOINT, {"path": "latest_committed_checkpoint"}
    )
    ok, reason = ex.validate_op(op)
    assert ok is False
    assert "no manager" in reason


def test_validate_op_accepts_load_checkpoint_with_manager():
    ex = _executor()
    ex.session._checkpoint_manager = object()  # any non-None
    op = fluid.TransitionIROp(
        "f", fluid.OpKind.LOAD_CHECKPOINT, {"path": "latest_committed_checkpoint"}
    )
    ok, _ = ex.validate_op(op)
    assert ok


def test_validate_op_rejects_migrate_pp_layers_without_runtime():
    ex = _executor()
    op = fluid.TransitionIROp(
        "f", fluid.OpKind.MIGRATE_PP_LAYERS, {"new_assignment": [0, 1]}
    )
    ok, reason = ex.validate_op(op)
    assert ok is False
    assert "PipelineRuntime" in reason


def test_validate_op_accepts_migrate_pp_layers_with_runtime():
    ex = _executor()
    ex.session._objects["pipeline_runtime"] = object()
    op = fluid.TransitionIROp(
        "f", fluid.OpKind.MIGRATE_PP_LAYERS, {"new_assignment": [0, 1]}
    )
    ok, _ = ex.validate_op(op)
    assert ok


def test_validate_op_rejects_reshard_without_target_mesh():
    ex = _executor()
    op = fluid.TransitionIROp("f", fluid.OpKind.RESHARD_DTENSOR, {})
    ok, reason = ex.validate_op(op)
    assert ok is False
    assert "target_mesh not set" in reason


def test_execute_aborts_on_validation_failure_before_mutation():
    """A plan that fails validate_op must NOT mutate session._objects."""
    ex = _executor()
    bad = fluid.TransitionIROp("bad", fluid.OpKind.LEASE_DEVICES, {"device_ids": []})
    plan = fluid.RecoveryPlan(
        id="validate-fail",
        action="x",
        target_state=fluid.simple_dp_state(2, policy=fluid.RecoveryPolicy()),
        ops=(bad,),
        certificate=fluid.Certificate(),
        cost=fluid.CostEstimate({}, 0.0),
    )
    with pytest.raises(ValueError, match="NACK"):
        ex.execute(plan)
    assert "leased_devices" not in ex.session._objects


def test_validate_op_default_pass_for_simple_ops():
    """Ops with no per-kind precondition should pass by default."""
    ex = _executor()
    op = fluid.TransitionIROp("f", fluid.OpKind.QUIESCE, {})
    ok, reason = ex.validate_op(op)
    assert ok and reason is None


def test_commit_drops_staged_priors():
    """On a clean commit, the staged prior values are released — not restored.
    (Verifies commit() does not accidentally roll back successful ops.)"""
    forward = fluid.TransitionIROp("f", fluid.OpKind.LEASE_DEVICES, {"device_ids": ["3"]})
    commit = fluid.TransitionIROp("c", fluid.OpKind.COMMIT_EPOCH, {"epoch": 1})
    plan = fluid.RecoveryPlan(
        id="commit-test",
        action="x",
        target_state=fluid.simple_dp_state(2, policy=fluid.RecoveryPolicy()),
        ops=(forward, commit),
        certificate=fluid.Certificate(),
        cost=fluid.CostEstimate({}, 0.0),
    )
    ex = _executor()
    ex.execute(plan)
    # Successful commit: live store keeps the new value.
    assert ex.session._objects.get("leased_devices") == ["3"]
    # No staged entries leaked.
    assert len(ex.staging) == 0
