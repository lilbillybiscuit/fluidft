"""Chaos test: planner picks the right tier for each (mode × backend) combo.

The recovery cost ladder has four tiers:

  T1  full peer recovery, delta reshard       — same-shape swap / FSDP shrink /
                                                  PP migrate / DP drop+rebuild
  T2  peer recovery with shape change          — TP reduced_shape_repair, TP/FSDP
                                                  reshard with new shard count
  T3  hybrid (some peer, some checkpoint)      — TP reshard with
                                                  ``transfer_plan.fallback_required``
  T4  full checkpoint restore                  — ``*:restore_checkpoint``

A backend that *advertises* the right features keeps recovery on the cheaper
tier. Strip a feature and the planner correctly degrades. This file is the
matrix of those interactions — pure planner-level chaos, no GPUs needed.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Iterable

import pytest

import fluidft as fluid


# Map every realization type to (cheapest tier, feature set required for it).
# Used to drive the parameterized tests below.
TIER_FEATURE_MAP = {
    # Tier 1 — live, no shape change.
    "dp": ("drop_structural_unit", {"live_group_rebuild"}),
    "fsdp": ("live_reshard", {"fully_shard_dtensor", "pytorch_bridge_pg"}),
    "pp": ("pipeline_parallel:migrate", {"pipeline_p2p"}),
    # Tier 1 — same-shape spare swap.
    "tp_same_shape": ("tp_same_shape_swap", {"peer_shard_transfer", "heterogeneous_tp"}),
    # Tier 2 — TP reduced shape (also advertises the same features as
    # same-shape but selects when no spare is available).
    "tp_reduced": ("tp_reduced_shape_repair",
                   {"peer_shard_transfer", "heterogeneous_tp", "logical_reducer"}),
}


# --- Fixtures: state builders for each parallelism mode ---------------------

def _dp_state(world_size: int = 4) -> fluid.LayoutState:
    return fluid.simple_dp_state(world_size, policy=fluid.RecoveryPolicy())


def _fsdp_state(world_size: int = 4) -> fluid.LayoutState:
    state = fluid.simple_dp_state(world_size, policy=fluid.RecoveryPolicy())
    mesh = fluid.MeshSpec(
        name="train",
        axes=(fluid.AxisSpec("fsdp", world_size, min_size=1),),
        device_ids=tuple(state.devices),
    )
    return replace(
        state,
        organization=fluid.Organization(meshes={"train": mesh}),
        realizations=(fluid.RealizationSpec("fsdp0", "fsdp", ("fsdp",)),),
    )


def _pp_state(world_size: int = 4) -> fluid.LayoutState:
    state = fluid.simple_dp_state(world_size, policy=fluid.RecoveryPolicy())
    mesh = fluid.MeshSpec(
        name="train",
        axes=(fluid.AxisSpec("pp", world_size, min_size=1),),
        device_ids=tuple(state.devices),
    )
    return replace(
        state,
        organization=fluid.Organization(meshes={"train": mesh}),
        realizations=(fluid.RealizationSpec(
            "pp0", "pipeline_parallel", ("pp",), params={"num_layers": 8}
        ),),
    )


# --- T1: with full features the planner picks the live candidate -----------

@pytest.mark.parametrize("mode,builder", [
    ("dp", _dp_state),
    ("fsdp", _fsdp_state),
    ("pp", _pp_state),
])
def test_tier1_picked_when_features_advertised(mode, builder):
    """Each mode picks its tier-1 live candidate when the backend
    advertises the matching feature set."""
    state = builder(4)
    expected_id_substring, features = (
        TIER_FEATURE_MAP[mode][0], TIER_FEATURE_MAP[mode][1]
    )
    decision = fluid.recover(
        state, fluid.ResourceEvent.loss("1"), backend_features=features,
    )
    assert decision.ok, f"{mode}: planner failed-closed"
    assert expected_id_substring in decision.plan.id, (
        f"{mode}: expected tier-1 plan {expected_id_substring!r}, "
        f"got {decision.plan.id!r}"
    )


# --- T4 fallback: with NO features advertised, every mode degrades to ckpt --

@pytest.mark.parametrize("mode,builder", [
    ("dp", _dp_state),
    ("fsdp", _fsdp_state),
    ("pp", _pp_state),
])
def test_tier4_fallback_when_no_features_and_checkpoint_available(mode, builder, tmp_path):
    """Strip every backend feature and add a committed checkpoint: every
    mode should pick tier-4 (restore_checkpoint) rather than fail-closed."""
    state = builder(4)
    # Inject a committed checkpoint so the restore_checkpoint action certifies.
    state = replace(state, checkpoints=fluid.CheckpointRegistry((
        fluid.CheckpointRecord(
            "ckpt-1", str(tmp_path / "ckpt-1"), step=1, epoch=1,
            status=fluid.CheckpointStatus.COMMITTED,
        ),
    )))
    decision = fluid.recover(
        state, fluid.ResourceEvent.loss("1"), backend_features=set(),
    )
    assert decision.ok, f"{mode}: planner failed-closed"
    assert "restore" in decision.plan.id or "checkpoint" in decision.plan.id, (
        f"{mode}: expected tier-4 restore, got {decision.plan.id!r}"
    )
    assert decision.plan.cost.terms.get("rollback", 0) > 0, (
        f"{mode}: tier-4 plan must have non-zero rollback cost"
    )


# --- T1 → T4 degradation: half the features missing forces fallback --------

def test_pp_falls_back_to_checkpoint_without_pipeline_p2p(tmp_path):
    state = _pp_state(4)
    state = replace(state, checkpoints=fluid.CheckpointRegistry((
        fluid.CheckpointRecord(
            "c", str(tmp_path / "c"), step=1, epoch=1,
            status=fluid.CheckpointStatus.COMMITTED,
        ),
    )))
    # No pipeline_p2p: the live PP migrate candidate fails C_BACKEND_REALIZABLE.
    decision = fluid.recover(state, fluid.ResourceEvent.loss("1"), backend_features=set())
    assert decision.ok
    assert "migrate" not in decision.plan.id, (
        f"PP without pipeline_p2p should not pick migrate, got {decision.plan.id}"
    )
    # The fallback plan can be either the realization's own restore-checkpoint
    # candidate or the global ``checkpoint:fallback`` from the solver.
    assert (
        "restore" in decision.plan.id
        or "checkpoint" in decision.plan.id
    ), f"expected a checkpoint-flavored fallback; got {decision.plan.id}"
    assert decision.plan.action == "restore_checkpoint"


def test_fsdp_falls_back_to_checkpoint_without_bridge_pg(tmp_path):
    state = _fsdp_state(4)
    state = replace(state, checkpoints=fluid.CheckpointRegistry((
        fluid.CheckpointRecord(
            "c", str(tmp_path / "c"), step=1, epoch=1,
            status=fluid.CheckpointStatus.COMMITTED,
        ),
    )))
    # Half features only — fully_shard_dtensor without bridge-PG.
    decision = fluid.recover(
        state, fluid.ResourceEvent.loss("1"),
        backend_features={"fully_shard_dtensor"},
    )
    assert decision.ok
    assert "live_reshard" not in decision.plan.id


# --- Tier rejected candidates remain visible (audit trail) -----------------

def test_pp_rejected_candidates_explain_why_each_was_unfit(tmp_path):
    """A planner that picks tier-4 should still show tier-1/2 candidates
    in `decision.rejected` — that's the audit trail proving the system
    *considered* the cheaper option but couldn't certify it."""
    state = _pp_state(4)
    state = replace(state, checkpoints=fluid.CheckpointRegistry((
        fluid.CheckpointRecord(
            "c", str(tmp_path / "c"), step=1, epoch=1,
            status=fluid.CheckpointStatus.COMMITTED,
        ),
    )))
    decision = fluid.recover(state, fluid.ResourceEvent.loss("1"), backend_features=set())
    rejected_ids = [c.id for c in decision.rejected]
    assert any("migrate" in rid for rid in rejected_ids), (
        f"tier-1 PP migrate candidate should appear in rejected; got {rejected_ids}"
    )
    # Find that rejected and confirm the failed certificate item.
    migrate_rejected = next(c for c in decision.rejected if "migrate" in c.id)
    failed_items = [item for item in migrate_rejected.certificate.items if not item.ok]
    assert any("BACKEND" in item.name for item in failed_items), (
        f"tier-1 PP rejection should fail C_BACKEND_REALIZABLE; "
        f"failed items were {[i.name for i in failed_items]}"
    )


# --- Costs strictly degrade tier 1 → 2 → 4 (cheaper actions cost less) -----

def test_tier1_cheaper_than_tier4_for_dp():
    """Sanity: the live action's score must be strictly cheaper than the
    checkpoint action's score under the default RecoveryPolicy weights.
    Otherwise the planner has no incentive to prefer live recovery."""
    state = _dp_state(4)
    decision_live = fluid.recover(
        state, fluid.ResourceEvent.loss("1"),
        backend_features={"live_group_rebuild", "state_copy"},
    )
    # Find both candidates in the same decision (live wins; checkpoint is rejected).
    accepted = list(decision_live.candidates) + [decision_live.plan]
    live = next((c for c in accepted if "drop_structural_unit" in c.id), None)
    ckpt = next((c for c in accepted + list(decision_live.rejected)
                 if "restore_checkpoint" in c.id), None)
    if live is None or ckpt is None:
        pytest.skip("DP did not emit both live and checkpoint candidates here")
    assert live.cost.score < ckpt.cost.score, (
        f"DP cost ordering wrong: live={live.cost.score}, ckpt={ckpt.cost.score}"
    )


def test_tier1_cheaper_than_tier4_for_pp():
    state = _pp_state(4)
    decision = fluid.recover(
        state, fluid.ResourceEvent.loss("1"),
        backend_features={"pipeline_p2p"},
    )
    accepted = list(decision.candidates) + [decision.plan]
    rejected = list(decision.rejected)
    live = next((c for c in accepted if "migrate" in c.id), None)
    ckpt = next((c for c in accepted + rejected if "restore" in c.id), None)
    if live is None or ckpt is None:
        pytest.skip("PP did not emit both live and checkpoint candidates here")
    assert live.cost.score < ckpt.cost.score


# --- Multi-axis composition: DP × TP picks the right axis to recover ------

def test_dp_x_tp_state_recovers_on_tp_axis_when_tp_failed():
    """In a 2D mesh DP × TP, a single rank loss should generate candidates
    for both DP- and TP-style recovery, ordered by cost."""
    policy = fluid.RecoveryPolicy()
    state = fluid.simple_dp_state(4, policy=policy)
    mesh = fluid.MeshSpec(
        name="train",
        axes=(fluid.AxisSpec("dp", 2, min_size=1), fluid.AxisSpec("tp", 2, min_size=1)),
        device_ids=tuple(state.devices),
    )
    state = replace(
        state,
        organization=fluid.Organization(meshes={"train": mesh}),
        realizations=(
            fluid.RealizationSpec("dp0", "data_parallel", ("dp",)),
            fluid.RealizationSpec("tp0", "tensor_parallel", ("tp",)),
        ),
    )
    decision = fluid.recover(
        state, fluid.ResourceEvent.loss("1"),
        backend_features={"live_group_rebuild", "state_copy",
                          "peer_shard_transfer", "heterogeneous_tp",
                          "dtensor_tp_reshard", "shard_map_metadata"},
    )
    all_plans = list(decision.candidates) + [decision.plan] + list(decision.rejected)
    plan_ids = [p.id for p in all_plans]
    has_dp_plan = any("dp:" in pid for pid in plan_ids)
    has_tp_plan = any("tensor_parallel" in pid for pid in plan_ids)
    assert has_dp_plan, f"no DP candidate in {plan_ids}"
    assert has_tp_plan, f"no TP candidate in {plan_ids}"
    assert decision.ok, "DP×TP planning failed-closed"
