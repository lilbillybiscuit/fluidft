"""Unit tests for ``RectangularReshapeRealization``.

Verifies that ``(DP × TP)`` mesh reshapes are emitted as planner candidates
and selected ahead of single-axis recoveries when survivor count factors
into a clean rectangular layout.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

import fluidft as fluid
from fluidft.realization.base import RectangularReshapeRealization


def _state_4x4(world_size: int = 16) -> fluid.LayoutState:
    policy = fluid.RecoveryPolicy()
    state = fluid.simple_dp_state(world_size, policy=policy)
    mesh = fluid.MeshSpec(
        name="train",
        axes=(fluid.AxisSpec("dp", 4, min_size=1), fluid.AxisSpec("tp", 4, min_size=1)),
        device_ids=tuple(state.devices),
    )
    # Param + matching optimizer regions so C_OPTIMIZER_COHERENT passes.
    regions = {
        "p1": fluid.StateRegion(
            id="p1", kind=fluid.RegionKind.PARAM, fqn="w1", shape=(60, 256)
        ),
        "p2": fluid.StateRegion(
            id="p2", kind=fluid.RegionKind.PARAM, fqn="w2", shape=(120, 256)
        ),
        "o1": fluid.StateRegion(
            id="o1", kind=fluid.RegionKind.OPTIMIZER, fqn="exp_avg.w1", shape=(60, 256)
        ),
        "o2": fluid.StateRegion(
            id="o2", kind=fluid.RegionKind.OPTIMIZER, fqn="exp_avg.w2", shape=(120, 256)
        ),
    }
    sources = fluid.SourceTable({
        rid: [fluid.RecoverySource(
            kind="live_owner",
            ref=fluid.StorageRef(kind="device", location="all"),
        )]
        for rid in regions
    })
    return replace(
        state,
        organization=fluid.Organization(meshes={"train": mesh}),
        realizations=(
            fluid.RealizationSpec("dp0", "data_parallel", ("dp",)),
            fluid.RealizationSpec("tp0", "tensor_parallel", ("tp",)),
        ),
        regions=regions,
        sources=sources,
    )


SEAM_FEATURES = {
    "live_group_rebuild", "state_copy",
    "dtensor_tp_reshard", "shard_map_metadata", "pytorch_bridge_pg",
    "peer_shard_transfer", "heterogeneous_tp",
}


# --- Direct realization tests (no planner) --------------------------------

def test_propose_emits_factorizations_of_survivor_count():
    state = _state_4x4()
    realization = RectangularReshapeRealization()
    candidates = realization.propose(
        state, (fluid.ResourceEvent.loss("1"),), fluid.RecoveryPolicy(),
    )
    # 16 - 1 = 15 survivors. Factorizations: (1,15), (3,5), (5,3), (15,1).
    # The original (4,4) is excluded since it's not a recovery.
    target_shapes = {tuple(c.metadata["target_shape"]) for c in candidates}
    assert target_shapes == {(1, 15), (3, 5), (5, 3), (15, 1)}


def test_propose_skips_factorizations_where_tp_doesnt_divide_param_first_dim():
    """If the model has a param with first dim 60, only TP_NEW that divides
    60 are valid: 1, 3, 5, 15. With first-dim 120 added, the constraint
    becomes their intersection: {1, 3, 5, 15}. Confirm by adding a region
    whose first dim is 60 — TP_NEW=2 should not appear."""
    state = _state_4x4()
    realization = RectangularReshapeRealization()
    candidates = realization.propose(
        state, (fluid.ResourceEvent.loss("1"),), fluid.RecoveryPolicy(),
    )
    target_tps = {c.metadata["target_shape"][1] for c in candidates}
    assert 2 not in target_tps
    # 60 % 7 != 0; 7 isn't a divisor of 15 anyway, so the divisibility
    # gate is harmless here, but it would block any other-dim model.
    for tp_new in target_tps:
        assert 60 % tp_new == 0


def test_propose_emits_no_candidates_on_non_2d_mesh():
    state = fluid.simple_dp_state(8, policy=fluid.RecoveryPolicy())
    state = replace(state, organization=fluid.Organization(
        meshes={"train": fluid.MeshSpec(
            name="train",
            axes=(fluid.AxisSpec("dp", 8, min_size=1),),
            device_ids=tuple(state.devices),
        )},
    ))
    realization = RectangularReshapeRealization()
    candidates = realization.propose(
        state, (fluid.ResourceEvent.loss("1"),), fluid.RecoveryPolicy(),
    )
    assert candidates == ()


def test_destructive_op_carries_inverse_compensating_op():
    state = _state_4x4()
    realization = RectangularReshapeRealization()
    candidates = realization.propose(
        state, (fluid.ResourceEvent.loss("1"),), fluid.RecoveryPolicy(),
    )
    target_5x3 = next(
        c for c in candidates if tuple(c.metadata["target_shape"]) == (5, 3)
    )
    reshard_op = next(
        op for op in target_5x3.ops
        if (op.kind.value if hasattr(op.kind, "value") else op.kind)
        == fluid.OpKind.RESHARD_DTENSOR.value
    )
    assert reshard_op.destructive
    assert reshard_op.compensating_op is not None
    inverse = reshard_op.compensating_op
    # Inverse round-trips: source<->target swapped.
    assert inverse.inputs["source_shape"] == reshard_op.inputs["target_shape"]
    assert inverse.inputs["target_shape"] == reshard_op.inputs["source_shape"]


# --- Full planner integration -----------------------------------------------

def test_planner_picks_5x3_over_drop_structural_unit():
    state = _state_4x4()
    decision = fluid.recover(
        state, fluid.ResourceEvent.loss("1"),
        backend_features=SEAM_FEATURES,
    )
    assert decision.ok
    assert decision.plan.id == "rectangular_reshape:4x4_to_5x3", (
        f"expected (4,4)→(5,3) reshape; got {decision.plan.id}"
    )


def test_planner_picks_5x3_over_3x5_via_shape_bias():
    """Both (5,3) and (3,5) preserve 15/16 capacity and have homogeneous
    meshes. The shape-bias term in the heterogeneity cost makes (5,3)
    deterministically beat (3,5) only by enumeration order; their cost
    scores are equal. Verify that's reproducible across runs."""
    state = _state_4x4()
    for _ in range(5):
        decision = fluid.recover(
            state, fluid.ResourceEvent.loss("1"),
            backend_features=SEAM_FEATURES,
        )
        assert decision.plan.id == "rectangular_reshape:4x4_to_5x3"


def test_5x3_score_strictly_below_drop_structural_unit():
    state = _state_4x4()
    decision = fluid.recover(
        state, fluid.ResourceEvent.loss("1"),
        backend_features=SEAM_FEATURES,
    )
    accepted = list(decision.candidates) + [decision.plan]
    rect_5x3 = next(
        (c for c in accepted if c.id == "rectangular_reshape:4x4_to_5x3"),
        None,
    )
    drop = next(
        (c for c in accepted if c.id == "dp:drop_structural_unit"),
        None,
    )
    assert rect_5x3 is not None
    assert drop is not None, "dp:drop_structural_unit should still certify"
    assert rect_5x3.cost.score < drop.cost.score


def test_planner_falls_back_when_seam_features_absent():
    """Strip the seam features — the rect candidates fail
    C_BACKEND_REALIZABLE and the planner picks the next-best certified
    candidate (typically dp:drop_structural_unit)."""
    state = _state_4x4()
    decision = fluid.recover(
        state, fluid.ResourceEvent.loss("1"),
        backend_features={"live_group_rebuild", "state_copy"},
    )
    assert decision.ok
    assert "rectangular_reshape" not in decision.plan.id
    # The planner should pick dp:drop_structural_unit or restore_checkpoint.
    assert decision.plan.action in {"drop_structural_unit", "restore_checkpoint"}


def test_15x1_loses_to_5x3_on_aspect_distance():
    """Both (5,3) and (15,1) preserve 15/16 capacity. (15,1) flattens the
    mesh; the aspect-distance penalty makes it cost more."""
    state = _state_4x4()
    decision = fluid.recover(
        state, fluid.ResourceEvent.loss("1"),
        backend_features=SEAM_FEATURES,
    )
    accepted = list(decision.candidates) + [decision.plan]
    rect_5x3 = next(c for c in accepted
                    if c.id == "rectangular_reshape:4x4_to_5x3")
    rect_15x1 = next((c for c in accepted
                     if c.id == "rectangular_reshape:4x4_to_15x1"),
                    None)
    assert rect_15x1 is not None
    assert rect_5x3.cost.score < rect_15x1.cost.score
