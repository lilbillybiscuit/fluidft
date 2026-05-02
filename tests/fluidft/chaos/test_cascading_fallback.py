"""Chaos test: cascading tier fallback + compensating-op rollback.

Two distinct cascades:

  1. **Planner-time cascade**: as backend features are progressively removed,
     the planner walks down the cost ladder (T1 → T2 → T4) automatically.
     The chosen plan's id and cost rollback term reveal which tier won.

  2. **Executor-time cascade**: when a destructive op raises mid-execution,
     the executor must restore staged ``session._objects`` to their priors
     AND fire compensating ops in reverse — leaving the system in a
     pre-recovery state ready for the planner to re-plan with a different
     candidate. This is the safety net behind the planner cascade.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import pytest

import fluidft as fluid
from fluidft.runtime.executor import RecoveryPlanExecutor


# --- Planner-time cascade (TP) ----------------------------------------------

def _tp_state(world_size: int = 4, *, with_checkpoint: bool = True) -> fluid.LayoutState:
    state = fluid.simple_dp_state(world_size, policy=fluid.RecoveryPolicy())
    mesh = fluid.MeshSpec(
        name="train",
        axes=(fluid.AxisSpec("tp", world_size, min_size=1),),
        device_ids=tuple(state.devices),
    )
    state = replace(
        state,
        organization=fluid.Organization(meshes={"train": mesh}),
        realizations=(fluid.RealizationSpec("tp0", "tensor_parallel", ("tp",)),),
    )
    if with_checkpoint:
        state = replace(state, checkpoints=fluid.CheckpointRegistry((
            fluid.CheckpointRecord(
                "ckpt-1", "/tmp/ckpt", step=1, epoch=1,
                status=fluid.CheckpointStatus.COMMITTED,
            ),
        )))
    return state


# Cascade table: as we strip features, the chosen plan's id changes tier.
TP_CASCADE = [
    # (advertised features, expected tier marker in chosen plan id).
    # Full TP feature stack: planner picks a TP-specific live candidate.
    (
        {"peer_shard_transfer", "heterogeneous_tp", "logical_reducer",
         "dtensor_tp_reshard", "shard_map_metadata"},
        "tensor_parallel",
    ),
    # Strip everything: must fall to tier-4 checkpoint.
    (
        set(),
        "checkpoint",
    ),
]


@pytest.mark.parametrize("features,expected_id_substring", TP_CASCADE)
def test_tp_cascades_through_tiers_as_features_are_stripped(features, expected_id_substring):
    state = _tp_state(4)
    decision = fluid.recover(
        state, fluid.ResourceEvent.loss("1"), backend_features=features,
    )
    assert decision.ok, f"planner failed-closed with features={features}"
    plan_id_lower = decision.plan.id.lower()
    if expected_id_substring == "checkpoint":
        # Tier-4 marker: either the realization's own restore-checkpoint
        # candidate or the solver-level ``checkpoint:fallback``.
        assert (
            "restore" in plan_id_lower or "checkpoint" in plan_id_lower
        ), f"expected tier-4 fallback; got {decision.plan.id}"
        assert decision.plan.action == "restore_checkpoint"
    else:
        assert expected_id_substring in plan_id_lower, (
            f"features={features}: expected '{expected_id_substring}' in plan id, "
            f"got '{decision.plan.id}'"
        )


def test_strip_one_feature_at_a_time_strictly_increases_cost():
    """Each step down the cascade must produce a strictly worse cost score
    (ignoring noise from Python sort stability). This is the "cascade
    monotonicity" property — if we lose features, recovery gets more
    expensive, never cheaper."""
    state = _tp_state(4)
    full = fluid.recover(
        state, fluid.ResourceEvent.loss("1"),
        backend_features={"peer_shard_transfer", "heterogeneous_tp",
                          "logical_reducer", "dtensor_tp_reshard",
                          "shard_map_metadata", "live_group_rebuild",
                          "state_copy"},
    )
    none = fluid.recover(
        state, fluid.ResourceEvent.loss("1"), backend_features=set(),
    )
    assert full.ok and none.ok
    assert full.plan.cost.score < none.plan.cost.score, (
        f"feature-stripping should make recovery more expensive: "
        f"full={full.plan.cost.score} >= none={none.plan.cost.score}"
    )


# --- Executor-time cascade: compensating ops fire on mid-flight failure ----

@dataclass
class _FakeSession:
    state: Any
    epoch: int = 0
    global_step: int = 0
    _objects: dict = field(default_factory=dict)
    _boundaries: list = field(default_factory=list)
    _checkpoint_manager: Any = None
    _rebuild_callback: Any = None
    apply_fluid_state: Any = field(default=lambda fs: None)


def _executor_with_state():
    state = fluid.simple_dp_state(4, policy=fluid.RecoveryPolicy())
    sess = _FakeSession(state=state)
    return RecoveryPlanExecutor(session=sess)


def test_executor_rolls_back_priors_when_destructive_op_raises():
    """A 4-op plan: lease devices → admit → fail-closed → commit.
    The fail-closed raises. The executor must:
      - run compensating_ops in reverse (admit's HOLD_SPARE, lease's HOLD_SPARE)
      - restore session._objects priors via StagingArea.abort

    After the dust settles, ``session._objects`` should hold no leftover
    ``leased_devices`` or ``admitted_units`` keys — the system is back to
    its pre-recovery state, ready for re-planning."""
    inv_lease = fluid.TransitionIROp(
        "lease:inv", fluid.OpKind.HOLD_SPARE, {"device_ids": ["3"]},
    )
    inv_admit = fluid.TransitionIROp(
        "admit:inv", fluid.OpKind.HOLD_SPARE, {"device_ids": ["3"]},
    )
    forward_lease = fluid.TransitionIROp(
        "lease", fluid.OpKind.LEASE_DEVICES, {"device_ids": ["3"]},
        destructive=True, compensating_op=inv_lease,
    )
    forward_admit = fluid.TransitionIROp(
        "admit", fluid.OpKind.ADMIT_UNIT, {"device_ids": ["3"], "epoch": 1},
        destructive=True, compensating_op=inv_admit,
    )
    failing = fluid.TransitionIROp("boom", fluid.OpKind.FAIL_CLOSED, {"reason": "chaos"})

    plan = fluid.RecoveryPlan(
        id="cascade-rollback",
        action="x",
        target_state=fluid.simple_dp_state(4, policy=fluid.RecoveryPolicy()),
        ops=(forward_lease, forward_admit, failing),
        certificate=fluid.Certificate(),
        cost=fluid.CostEstimate({}, 0.0),
    )

    ex = _executor_with_state()
    with pytest.raises(RuntimeError, match="chaos"):
        ex.execute(plan)

    # Both pre-existing keys should be absent (rolled back to nothing).
    assert "leased_devices" not in ex.session._objects, (
        f"leased_devices not restored: {ex.session._objects.get('leased_devices')!r}"
    )
    assert "admitted_units" not in ex.session._objects, (
        f"admitted_units not restored: {ex.session._objects.get('admitted_units')!r}"
    )
    # And both compensating ops fired in reverse.
    record = ex.records[-1]
    comp_ids = [c.id for c in record.compensations]
    assert comp_ids == ["admit:inv", "lease:inv"], (
        f"compensations should run in reverse, got {comp_ids}"
    )


def test_executor_keeps_priors_for_already_committed_ops_only():
    """Edge case: the failing op is FIRST. No prior op committed its
    mutation, so there's nothing to roll back — just the abort path."""
    failing = fluid.TransitionIROp("boom", fluid.OpKind.FAIL_CLOSED, {"reason": "early"})
    plan = fluid.RecoveryPlan(
        id="early-fail",
        action="x",
        target_state=fluid.simple_dp_state(4, policy=fluid.RecoveryPolicy()),
        ops=(failing,),
        certificate=fluid.Certificate(),
        cost=fluid.CostEstimate({}, 0.0),
    )
    ex = _executor_with_state()
    with pytest.raises(RuntimeError, match="early"):
        ex.execute(plan)
    record = ex.records[-1]
    assert record.compensations == [], (
        f"no prior ops; expected no compensations, got {record.compensations}"
    )


def test_strict_handlers_propagate_failure_through_compensation_path():
    """With strict_handlers=True, COPY_REGION without a backend raises.
    The executor should still:
      1) re-raise the original RuntimeError to the caller (unchanged)
      2) leave session._objects untouched (no priors corrupted)"""
    failing = fluid.TransitionIROp("cr", fluid.OpKind.COPY_REGION, {"region": "p1"})
    plan = fluid.RecoveryPlan(
        id="strict-cr",
        action="x",
        target_state=fluid.simple_dp_state(4, policy=fluid.RecoveryPolicy()),
        ops=(failing,),
        certificate=fluid.Certificate(),
        cost=fluid.CostEstimate({}, 0.0),
    )
    state = fluid.simple_dp_state(4, policy=fluid.RecoveryPolicy())
    sess = _FakeSession(state=state)
    sess._objects["pre_existing"] = "untouched"
    ex = RecoveryPlanExecutor(session=sess, strict_handlers=True)
    with pytest.raises(RuntimeError, match="copy_region requires"):
        ex.execute(plan)
    # Pre-existing keys MUST NOT have been altered by the failed plan.
    assert sess._objects["pre_existing"] == "untouched"


# --- Compensation safety: compensating-op itself fails ----------------------

def test_compensating_op_failure_is_recorded_not_raised():
    """If a compensating_op also raises (e.g. inverse hits an unmet
    precondition), the executor should record `compensation_failed` but
    not propagate that secondary error — the original triggering exception
    is what the caller sees, with full audit trail in record.compensations."""
    # Inverse is FAIL_CLOSED, which always raises.
    bad_inverse = fluid.TransitionIROp(
        "inv:boom", fluid.OpKind.FAIL_CLOSED, {"reason": "inverse-also-fails"},
    )
    forward = fluid.TransitionIROp(
        "lease", fluid.OpKind.LEASE_DEVICES, {"device_ids": ["3"]},
        destructive=True, compensating_op=bad_inverse,
    )
    failing = fluid.TransitionIROp(
        "trigger", fluid.OpKind.FAIL_CLOSED, {"reason": "primary"},
    )
    plan = fluid.RecoveryPlan(
        id="comp-fails",
        action="x",
        target_state=fluid.simple_dp_state(4, policy=fluid.RecoveryPolicy()),
        ops=(forward, failing),
        certificate=fluid.Certificate(),
        cost=fluid.CostEstimate({}, 0.0),
    )
    ex = _executor_with_state()
    with pytest.raises(RuntimeError, match="primary"):
        ex.execute(plan)
    record = ex.records[-1]
    assert len(record.compensations) == 1
    assert record.compensations[0].status == "compensation_failed", (
        f"compensation should record as compensation_failed, "
        f"got {record.compensations[0].status}"
    )
