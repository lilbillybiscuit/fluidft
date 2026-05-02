"""Unit tests for `_transactional` in `planner/solver.py`.

Verifies design §13's "no destructive migration before commit unless restart-
based, has compensating_op, or is preceded by a staging op" rule.
"""
from __future__ import annotations

import fluidft as fluid
from fluidft.planner.solver import _transactional
from fluidft.realization.base import TargetLayout


def _state():
    return fluid.simple_dp_state(2, policy=fluid.RecoveryPolicy())


def _target(ops):
    return TargetLayout(id="t", action="x", state=_state(), ops=tuple(ops))


def _transactional_ok(ops) -> bool:
    ok, _reason = _transactional(_target(ops))
    return ok


def test_empty_ops_fails():
    assert _transactional_ok([]) is False


def test_only_commit_passes_when_no_destructive():
    ops = [fluid.TransitionIROp("c", fluid.OpKind.COMMIT_EPOCH, {})]
    assert _transactional_ok(ops) is True


def test_destructive_without_staging_fails():
    ops = [
        fluid.TransitionIROp("r", fluid.OpKind.REBUILD_GROUP, {}, destructive=True),
        fluid.TransitionIROp("c", fluid.OpKind.COMMIT_EPOCH, {}),
    ]
    assert _transactional_ok(ops) is False


def test_destructive_with_quiesce_passes():
    ops = [
        fluid.TransitionIROp("q", fluid.OpKind.QUIESCE, {}),
        fluid.TransitionIROp("r", fluid.OpKind.REBUILD_GROUP, {}, destructive=True),
        fluid.TransitionIROp("c", fluid.OpKind.COMMIT_EPOCH, {}),
    ]
    assert _transactional_ok(ops) is True


def test_destructive_with_lease_devices_passes():
    ops = [
        fluid.TransitionIROp("l", fluid.OpKind.LEASE_DEVICES, {}),
        fluid.TransitionIROp("r", fluid.OpKind.REBUILD_GROUP, {}, destructive=True),
        fluid.TransitionIROp("c", fluid.OpKind.COMMIT_EPOCH, {}),
    ]
    assert _transactional_ok(ops) is True


def test_destructive_with_copy_region_passes():
    ops = [
        fluid.TransitionIROp("k", fluid.OpKind.COPY_REGION, {}),
        fluid.TransitionIROp("r", fluid.OpKind.REBUILD_GROUP, {}, destructive=True),
        fluid.TransitionIROp("c", fluid.OpKind.COMMIT_EPOCH, {}),
    ]
    assert _transactional_ok(ops) is True


def test_load_checkpoint_is_restart_based():
    ops = [
        fluid.TransitionIROp("e", fluid.OpKind.EXIT_FOR_RESTART, {}),
        fluid.TransitionIROp("l", fluid.OpKind.LOAD_CHECKPOINT, {}, destructive=True),
        fluid.TransitionIROp("c", fluid.OpKind.COMMIT_EPOCH, {}),
    ]
    assert _transactional_ok(ops) is True


def test_missing_commit_fails():
    ops = [fluid.TransitionIROp("q", fluid.OpKind.QUIESCE, {})]
    assert _transactional_ok(ops) is False


def test_compensating_op_satisfies_destructive_constraint():
    """REBUILD_GROUP's only valid inverse kind is REBUILD_GROUP itself."""
    inverse = fluid.TransitionIROp("inv", fluid.OpKind.REBUILD_GROUP, {})
    ops = [
        fluid.TransitionIROp("r", fluid.OpKind.REBUILD_GROUP, {}, destructive=True, compensating_op=inverse),
        fluid.TransitionIROp("c", fluid.OpKind.COMMIT_EPOCH, {}),
    ]
    assert _transactional_ok(ops) is True


def test_invalid_inverse_kind_rejected():
    """A wrong-kind compensating_op must NOT satisfy the check (catches NO_OP-style stubs)."""
    inverse = fluid.TransitionIROp("inv", fluid.OpKind.MARK_DEGRADED, {})
    ops = [
        fluid.TransitionIROp("r", fluid.OpKind.REBUILD_GROUP, {}, destructive=True, compensating_op=inverse),
        fluid.TransitionIROp("c", fluid.OpKind.COMMIT_EPOCH, {}),
    ]
    ok, reason = _transactional(_target(ops))
    assert ok is False
    assert "compensating_op invalid" in reason


def test_lease_devices_with_disjoint_inverse_devices_rejected():
    """LEASE_DEVICES → HOLD_SPARE inverse must reference overlapping devices."""
    inverse = fluid.TransitionIROp("inv", fluid.OpKind.HOLD_SPARE, {"device_ids": ["99"]})
    ops = [
        fluid.TransitionIROp(
            "l", fluid.OpKind.LEASE_DEVICES, {"device_ids": ["3"]},
            destructive=True, compensating_op=inverse,
        ),
        fluid.TransitionIROp("c", fluid.OpKind.COMMIT_EPOCH, {}),
    ]
    ok, reason = _transactional(_target(ops))
    assert ok is False
    assert "disjoint from forward" in reason


def test_migrate_pp_layers_round_trip_required():
    """MIGRATE_PP_LAYERS inverse new_assignment must equal forward old_assignment."""
    fwd_inputs = {"old_assignment": [0, 0, 1, 1], "new_assignment": [0, 0, 0, 1]}
    bad_inverse = fluid.TransitionIROp(
        "inv", fluid.OpKind.MIGRATE_PP_LAYERS, {"new_assignment": [9, 9, 9, 9]}
    )
    ops = [
        fluid.TransitionIROp(
            "m", fluid.OpKind.MIGRATE_PP_LAYERS, fwd_inputs,
            destructive=True, compensating_op=bad_inverse,
        ),
        fluid.TransitionIROp("c", fluid.OpKind.COMMIT_EPOCH, {}),
    ]
    ok, reason = _transactional(_target(ops))
    assert ok is False
    assert "old_assignment" in reason or "round-trip" in reason


def test_migrate_pp_layers_round_trip_passes_when_correct():
    fwd_inputs = {"old_assignment": [0, 0, 1, 1], "new_assignment": [0, 0, 0, 1]}
    inverse = fluid.TransitionIROp(
        "inv", fluid.OpKind.MIGRATE_PP_LAYERS, {"new_assignment": [0, 0, 1, 1]}
    )
    ops = [
        fluid.TransitionIROp(
            "m", fluid.OpKind.MIGRATE_PP_LAYERS, fwd_inputs,
            destructive=True, compensating_op=inverse,
        ),
        fluid.TransitionIROp("c", fluid.OpKind.COMMIT_EPOCH, {}),
    ]
    assert _transactional_ok(ops) is True


def test_realization_emitted_plans_satisfy_check():
    """Every TargetLayout produced by DataParallel for plain events must
    pass _transactional. This is a regression guard against future
    realization changes that emit destructive ops without staging."""
    state = _state()
    policy = fluid.RecoveryPolicy()
    from fluidft.realization.base import default_realizations

    realizations = default_realizations(state)
    events = [
        fluid.ResourceEvent.degrade("1", 0.5),
        fluid.ResourceEvent.degrade("1", 0.05),
        fluid.ResourceEvent.loss("1"),
    ]
    for ev in events:
        for r in realizations:
            for candidate in r.propose(state, (ev,), policy):
                ok, reason = _transactional(candidate)
                assert ok, (
                    f"realization {r.__class__.__name__} candidate "
                    f"{candidate.id} fails _transactional: {reason}"
                )
