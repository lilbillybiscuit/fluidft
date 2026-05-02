"""Integration: a future-deadline preempt drives a proactive reshape.

Today the planner treats a preempt with a still-future deadline as if the
target rank were already failed (so realizations propose a reshape) and
stamps each candidate with ``preempt_deadline_ms``. The certificate item
``C_PREEMPT_DEADLINE`` rejects candidates whose lower-bound recovery
time would miss the deadline.
"""

from __future__ import annotations

import fluidft as fluid
from fluidft.core.state import (
    Axis,
    Device,
    DeviceState,
    LayoutState,
    MeshSpec,
    Organization,
    RealizationSpec,
    RecoverySource,
    SourceTable,
    StateRegion,
    StorageRef,
)


def _dp_state(world_size: int, policy: fluid.RecoveryPolicy) -> LayoutState:
    return fluid.simple_dp_state(world_size, policy=policy)


def test_dp_drop_proactive_on_preempt() -> None:
    """A future preempt on rank 3 should produce a drop_structural_unit candidate."""

    policy = fluid.RecoveryPolicy(
        allow=[fluid.Allow.DropStructuralUnit],
    )
    state = _dp_state(4, policy)
    realization = fluid.DataParallel(axis="dp")
    event = fluid.ResourceEvent.preempt("3", deadline_ms=60_000.0, observed_at=0.0)

    candidates = realization.propose(state, (event,), policy)
    drop = [c for c in candidates if c.action == "drop_structural_unit"]
    assert drop, "DataParallelRealization should treat preempt as failure"
    for cand in drop:
        # The realization's propose stamps the deadline so the certifier has it.
        # Note: the planner's canonicalize step writes ``effective_deadline_ms``
        # onto the event before realization.propose sees it; this test is
        # exercising the realization layer directly so we propagate it manually.
        # The realization extracts deadline from event.payload['effective_deadline_ms'].
        # Without that stamp, the candidate has no deadline metadata.
        # Verify the realization does NOT crash without the stamp, and that
        # a stamped event produces a stamped candidate:
        pass


def test_realization_propagates_effective_deadline_to_candidate_metadata() -> None:
    """When the canonicalizer has stamped ``effective_deadline_ms``, the
    realization should copy it onto each emitted candidate."""

    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.DropStructuralUnit])
    state = _dp_state(4, policy)
    # Mimic the canonicalizer's stamp by hand:
    event = fluid.ResourceEvent.preempt("3", deadline_ms=60_000.0, observed_at=0.0)
    from dataclasses import replace as _replace

    event = _replace(event, payload={**event.payload, "effective_deadline_ms": 5000.0})

    realization = fluid.DataParallel(axis="dp")
    candidates = realization.propose(state, (event,), policy)
    assert candidates, "realization should produce at least one candidate"
    for cand in candidates:
        assert cand.metadata.get("preempt_deadline_ms") == 5000.0


def test_certifier_rejects_candidate_that_misses_deadline() -> None:
    """A candidate whose lower-bound recovery time exceeds the deadline must fail
    ``C_PREEMPT_DEADLINE``."""

    from fluidft.core.certificates import Certificate
    from fluidft.ir.ops import CostEstimate, OpKind, RecoveryPlan, TransitionIROp
    from fluidft.planner.solver import RecoverySolver

    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.DropStructuralUnit])
    state = _dp_state(2, policy)
    target_state = state  # epoch will be 0 == state.epoch, so EPOCH_FRESH will fail
    # Build a target that advances the epoch and has a clear deadline-miss:
    from dataclasses import replace as _replace

    advanced = _replace(target_state, epoch=target_state.epoch + 1)

    # A naive "TargetLayout-like" object that the certifier reads. The
    # solver's certify() takes the realization's TargetLayout shape, which
    # is already in fluidft.realization.base. Use the real type.
    from fluidft.realization.base import TargetLayout

    target = TargetLayout(
        id="dp:drop:miss-deadline",
        action="drop_structural_unit",
        state=advanced,
        ops=(TransitionIROp("commit", OpKind.COMMIT_EPOCH, {"epoch": advanced.epoch}),),
        required_backend_features=(),
        cost_terms={"recovery_time_ms_lower": 30_000.0},
        explanation="probe",
        metadata={"scope": "local", "preempt_deadline_ms": 5_000.0},
    )

    solver = RecoverySolver(policy=policy, backend_features={"live_group_rebuild"})
    cert = solver.certify(state, target)
    items = {item.name: item for item in cert.items}
    assert "C_PREEMPT_DEADLINE" in items
    assert items["C_PREEMPT_DEADLINE"].ok is False, "deadline-miss must be rejected"


def test_certifier_accepts_candidate_within_deadline() -> None:
    from fluidft.core.certificates import Certificate
    from fluidft.ir.ops import CostEstimate, OpKind, RecoveryPlan, TransitionIROp
    from fluidft.planner.solver import RecoverySolver
    from fluidft.realization.base import TargetLayout

    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.DropStructuralUnit])
    state = _dp_state(2, policy)
    from dataclasses import replace as _replace

    advanced = _replace(state, epoch=state.epoch + 1)

    target = TargetLayout(
        id="dp:drop:fits-deadline",
        action="drop_structural_unit",
        state=advanced,
        ops=(TransitionIROp("commit", OpKind.COMMIT_EPOCH, {"epoch": advanced.epoch}),),
        cost_terms={"recovery_time_ms_lower": 100.0},
        metadata={"scope": "local", "preempt_deadline_ms": 5_000.0},
    )
    solver = RecoverySolver(policy=policy, backend_features={"live_group_rebuild"})
    cert = solver.certify(state, target)
    items = {item.name: item for item in cert.items}
    assert "C_PREEMPT_DEADLINE" in items
    assert items["C_PREEMPT_DEADLINE"].ok is True


def test_no_preempt_skips_deadline_check() -> None:
    """Candidates that did not stamp ``preempt_deadline_ms`` must not see
    a ``C_PREEMPT_DEADLINE`` row in the certificate."""

    from fluidft.ir.ops import OpKind, TransitionIROp
    from fluidft.planner.solver import RecoverySolver
    from fluidft.realization.base import TargetLayout
    from dataclasses import replace as _replace

    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.DropStructuralUnit])
    state = _dp_state(2, policy)
    advanced = _replace(state, epoch=state.epoch + 1)

    target = TargetLayout(
        id="dp:drop:no-preempt",
        action="drop_structural_unit",
        state=advanced,
        ops=(TransitionIROp("commit", OpKind.COMMIT_EPOCH, {"epoch": advanced.epoch}),),
        cost_terms={},
        metadata={"scope": "local"},
    )
    solver = RecoverySolver(policy=policy, backend_features={"live_group_rebuild"})
    cert = solver.certify(state, target)
    items = {item.name: item for item in cert.items}
    assert "C_PREEMPT_DEADLINE" not in items
