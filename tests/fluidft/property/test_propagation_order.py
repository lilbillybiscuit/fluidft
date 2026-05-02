"""Property tests: PropagationPolicy.order tie-breaks among equal-cost candidates.

Today every TargetLayout is tagged with ``metadata["scope"]`` (one of
``"local"``, ``"scoped"``, ``"cohort"``). The solver's cost sort uses the
candidate's ``policy.objective.score`` first, then breaks ties by the
position of ``scope`` in ``policy.propagation.order``.

These tests do not pretend the cost model produces ties on every fault.
They instead synthesise a candidate set with equal cost-vector terms by
constructing two TargetLayouts directly and exercising the solver's tie-
break path. The behaviour we assert is structural: the order in which
the policy lists scope modes is honoured.
"""

from __future__ import annotations

import itertools

import pytest

import fluidft as fluid
from fluidft.api.policy import PropagationMode, PropagationPolicy, RecoveryPolicy
from fluidft.planner.solver import _propagation_order_index


_ALL_ORDERS = list(itertools.permutations([PropagationMode.LOCAL, PropagationMode.SCOPED, PropagationMode.COHORT]))


@pytest.mark.parametrize("order", _ALL_ORDERS)
def test_propagation_index_orders_scope_consistently(order) -> None:
    policy = RecoveryPolicy(propagation=PropagationPolicy(order=tuple(order)))
    key = _propagation_order_index(policy)
    keys = {mode.value: key(mode.value) for mode in order}
    sorted_modes = sorted(keys, key=keys.get)
    assert sorted_modes == [mode.value for mode in order]


def test_propagation_index_unknown_scope_sorts_last() -> None:
    policy = RecoveryPolicy(propagation=PropagationPolicy(order=tuple([PropagationMode.LOCAL, PropagationMode.SCOPED])))
    key = _propagation_order_index(policy)
    assert key("local") == 0
    assert key("scoped") == 1
    # No "cohort" in the order tuple -> sorts after both
    assert key("cohort") > key("scoped")
    # ``None`` (no scope metadata) sorts last
    assert key(None) > key("cohort")


def test_dp_drop_candidate_is_tagged_local() -> None:
    """The structural-drop candidate from DataParallelRealization is local."""

    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.DropStructuralUnit])
    state = fluid.simple_dp_state(4, policy=policy)
    realization = fluid.DataParallel(axis="dp")
    candidates = realization.propose(
        state, (fluid.ResourceEvent.loss("3"),), policy
    )
    drop_candidates = [c for c in candidates if c.action == "drop_structural_unit"]
    assert drop_candidates, "DataParallelRealization should emit drop_structural_unit"
    for cand in drop_candidates:
        assert cand.metadata.get("scope") == "local"


def test_dp_rebalance_candidate_is_tagged_cohort() -> None:
    """A weight-only rebalance hits every replica uniformly -> cohort scope."""

    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.RebalanceWork])
    state = fluid.simple_dp_state(4, policy=policy)
    realization = fluid.DataParallel(axis="dp")
    candidates = realization.propose(
        state, (fluid.ResourceEvent.degrade("1", 0.4),), policy
    )
    rebalance = [c for c in candidates if c.action == "rebalance_work"]
    assert rebalance, "DataParallelRealization should emit rebalance_work"
    assert rebalance[0].metadata.get("scope") == "cohort"


def test_solver_tie_breaks_by_propagation_order() -> None:
    """When two candidates score equally, the policy's propagation order picks the winner."""

    from dataclasses import replace

    from fluidft.core.certificates import Certificate
    from fluidft.ir.ops import CostEstimate, OpKind, RecoveryPlan, TransitionIROp

    plan_local = RecoveryPlan(
        id="dp:local",
        action="drop_structural_unit",
        target_state=fluid.simple_dp_state(2, policy=fluid.RecoveryPolicy()),
        ops=(
            TransitionIROp("commit", OpKind.COMMIT_EPOCH, {"epoch": 1}),
        ),
        certificate=Certificate(),
        cost=CostEstimate({}, score=10.0),
        metadata={"scope": "local"},
    )
    plan_cohort = replace(plan_local, id="dp:cohort", metadata={"scope": "cohort"})
    plan_scoped = replace(plan_local, id="dp:scoped", metadata={"scope": "scoped"})

    candidates = [plan_cohort, plan_local, plan_scoped]
    # Order: LOCAL first
    policy_local_first = RecoveryPolicy(
        propagation=PropagationPolicy(
            order=(PropagationMode.LOCAL, PropagationMode.SCOPED, PropagationMode.COHORT)
        )
    )
    key = _propagation_order_index(policy_local_first)
    sorted_local = sorted(candidates, key=lambda p: (p.cost.score, key(p.metadata.get("scope"))))
    assert sorted_local[0].id == "dp:local"

    # Order: COHORT first
    policy_cohort_first = RecoveryPolicy(
        propagation=PropagationPolicy(
            order=(PropagationMode.COHORT, PropagationMode.SCOPED, PropagationMode.LOCAL)
        )
    )
    key = _propagation_order_index(policy_cohort_first)
    sorted_cohort = sorted(candidates, key=lambda p: (p.cost.score, key(p.metadata.get("scope"))))
    assert sorted_cohort[0].id == "dp:cohort"

    # Order: SCOPED first
    policy_scoped_first = RecoveryPolicy(
        propagation=PropagationPolicy(
            order=(PropagationMode.SCOPED, PropagationMode.LOCAL, PropagationMode.COHORT)
        )
    )
    key = _propagation_order_index(policy_scoped_first)
    sorted_scoped = sorted(candidates, key=lambda p: (p.cost.score, key(p.metadata.get("scope"))))
    assert sorted_scoped[0].id == "dp:scoped"


def test_propagation_does_not_override_cost() -> None:
    """A higher-cost candidate should never beat a lower-cost one even if the
    scope appears earlier in the policy ordering."""

    from dataclasses import replace

    from fluidft.core.certificates import Certificate
    from fluidft.ir.ops import CostEstimate, OpKind, RecoveryPlan, TransitionIROp

    plan_low = RecoveryPlan(
        id="low",
        action="drop_structural_unit",
        target_state=fluid.simple_dp_state(2, policy=fluid.RecoveryPolicy()),
        ops=(TransitionIROp("commit", OpKind.COMMIT_EPOCH, {"epoch": 1}),),
        certificate=Certificate(),
        cost=CostEstimate({}, score=5.0),
        metadata={"scope": "cohort"},
    )
    plan_high = replace(plan_low, id="high", cost=CostEstimate({}, score=100.0), metadata={"scope": "local"})
    policy = RecoveryPolicy(
        propagation=PropagationPolicy(
            order=(PropagationMode.LOCAL, PropagationMode.SCOPED, PropagationMode.COHORT)
        )
    )
    key = _propagation_order_index(policy)
    sorted_plans = sorted([plan_low, plan_high], key=lambda p: (p.cost.score, key(p.metadata.get("scope"))))
    # Cost wins over scope ordering: even though local-scope appears first
    # in the policy, the lower-cost cohort-scope plan should be picked.
    assert sorted_plans[0].id == "low"
