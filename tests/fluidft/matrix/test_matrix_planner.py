"""Parametric planner matrix.

Three properties that every (mesh, fault, mechanism, propagation,
backend-features, spare-count) tuple must satisfy:

1. The planner returns a ``RecoveryDecision`` (no exception) and either
   produces a feasible plan or correctly emits ``fail_closed``.
2. The chosen plan's cost score is at most every other accepted plan's
   score (lowest-cost feasible). Tie-break by ``policy.propagation.order``
   is allowed.
3. ``recover()`` runs inside a tight latency budget. World ≤ 16 must
   land under 100 ms.

Run the small tier in CI by default; opt into the larger tier with
``--matrix-large``.
"""

from __future__ import annotations

import os
import time

import pytest

from fluidft.planner import recover
from fluidft.sim.planner_scenarios import _policy_for, _state_for

from . import _generator


def pytest_addoption(parser):  # type: ignore[no-untyped-def]
    parser.addoption(
        "--matrix-large",
        action="store_true",
        default=False,
        help="Run the larger matrix tier (more shapes, faults, propagation orders).",
    )


def _tier(request) -> str:
    if request.config.getoption("--matrix-large", default=False):
        return "large"
    if os.environ.get("FLUIDFT_MATRIX_LARGE") == "1":
        return "large"
    return "small"


def pytest_generate_tests(metafunc):  # type: ignore[no-untyped-def]
    if "scenario" in metafunc.fixturenames:
        tier = _tier(metafunc)
        scenarios = list(_generator.generate_scenarios(tier=tier))
        metafunc.parametrize("scenario", scenarios, ids=[s.id for s in scenarios])


_LATENCY_BUDGET_MS = {
    16: 100.0,
    64: 500.0,
    1024: 5000.0,
}


def _budget_ms(world_size: int) -> float:
    for cap in sorted(_LATENCY_BUDGET_MS):
        if world_size <= cap:
            return _LATENCY_BUDGET_MS[cap]
    return float("inf")


def test_scenario_decision_is_well_formed(scenario) -> None:
    policy = _policy_for(scenario)
    state = _state_for(scenario, policy)
    start = time.perf_counter()
    decision = recover(
        state,
        scenario.event,
        policy=policy,
        backend_features=set(scenario.backend_features),
    )
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    # Property 1: no crash, plan is well-formed.
    assert decision.plan is not None
    assert decision.plan.action  # non-empty string

    # Property 1b: ok or fail_closed is the only acceptable outcome.
    if not decision.ok:
        assert decision.plan.action in {"fail_closed", "restore_checkpoint"}, (
            f"unexpected non-ok plan {decision.plan.action} for scenario {scenario.id}"
        )

    # Property 3: latency budget. Use sum(axes) as a world-size proxy
    # (LayoutState.devices is the actual world; same number for these
    # rectangular meshes).
    world_size = len(state.devices)
    budget = _budget_ms(world_size)
    assert elapsed_ms <= budget, (
        f"recover() took {elapsed_ms:.1f}ms (>{budget:.0f}ms budget) for "
        f"world={world_size} on scenario {scenario.id}"
    )


def test_scenario_chosen_plan_is_lowest_cost_among_accepted(scenario) -> None:
    policy = _policy_for(scenario)
    state = _state_for(scenario, policy)
    decision = recover(
        state,
        scenario.event,
        policy=policy,
        backend_features=set(scenario.backend_features),
    )
    accepted = [c for c in decision.candidates if c.certificate.ok]
    if not accepted:
        # fail_closed / checkpoint fallback path; nothing to compare.
        return
    selected_score = decision.plan.cost.score
    for cand in accepted:
        assert cand.cost.score >= selected_score - 1e-9, (
            f"plan {decision.plan.id} (score {selected_score}) lost to "
            f"{cand.id} (score {cand.cost.score}) on scenario {scenario.id}"
        )
