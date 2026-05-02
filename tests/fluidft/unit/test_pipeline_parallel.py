"""Unit tests for the real `PipelineParallelRealization`.

Verifies the planning emit (5-op tuple, compensating_op populated, all
certificates pass). The actual P2P migration via `PipelineRuntime.migrate_to`
is exercised in an integration test gated on torch.distributed.
"""
from __future__ import annotations

from dataclasses import replace

import fluidft as fluid
from fluidft.realization.base import (
    PipelineParallelRealization,
    _contiguous_assignment,
    _plan_shrink_assignment,
)


def _pp_state(world_size: int = 4):
    """Build a simple PP-only state on `world_size` ranks."""
    policy = fluid.RecoveryPolicy()
    state = fluid.simple_dp_state(world_size, policy=policy)
    mesh = fluid.MeshSpec(
        name="train",
        axes=(fluid.AxisSpec("pp", world_size, min_size=1),),
        device_ids=tuple(state.devices),
    )
    return replace(
        state,
        organization=fluid.Organization(meshes={"train": mesh}),
        realizations=(fluid.RealizationSpec("pp0", "pipeline_parallel", ("pp",), params={"num_layers": 8}),),
    )


# --- Pure-Python planning helpers --------------------------------------------

def test_contiguous_assignment_distributes_evenly():
    assert _contiguous_assignment(8, (0, 1, 2, 3)) == [0, 0, 1, 1, 2, 2, 3, 3]


def test_contiguous_assignment_handles_remainder():
    # 8 layers across 3 ranks: chunks 3, 3, 2 (extras go to earliest stages).
    assert _contiguous_assignment(8, (0, 1, 2)) == [0, 0, 0, 1, 1, 1, 2, 2]


def test_plan_shrink_redistributes_dropped_layers():
    current = [0, 0, 1, 1, 2, 2, 3, 3]
    shrunk = _plan_shrink_assignment(current, (0, 1, 2, 3), dropped_rank=1)
    assert shrunk == [0, 0, 0, 2, 2, 2, 3, 3]


def test_plan_shrink_rejects_unknown_dropped_rank():
    import pytest
    with pytest.raises(ValueError):
        _plan_shrink_assignment([0, 1], (0, 1), dropped_rank=99)


# --- Realization propose() ----------------------------------------------------

def test_propose_emits_5_op_tuple_for_loss():
    state = _pp_state(4)
    realization = PipelineParallelRealization(axis="pp", num_layers=8)
    candidates = realization.propose(
        state,
        (fluid.ResourceEvent.loss("1"),),
        fluid.RecoveryPolicy(),
    )
    migrate_candidates = [c for c in candidates if "migrate" in c.id]
    assert len(migrate_candidates) == 1
    candidate = migrate_candidates[0]
    op_kinds = [op.kind.value if hasattr(op.kind, "value") else op.kind for op in candidate.ops]
    assert op_kinds == [
        fluid.OpKind.QUIESCE.value,
        fluid.OpKind.MIGRATE_PP_LAYERS.value,
        fluid.OpKind.REBUILD_PIPELINE_SCHEDULE.value,
        fluid.OpKind.UPDATE_PIPELINE_RANKS.value,
        fluid.OpKind.COMMIT_EPOCH.value,
    ]


def test_migrate_op_carries_compensating_op():
    state = _pp_state(4)
    realization = PipelineParallelRealization(axis="pp", num_layers=8)
    candidates = realization.propose(state, (fluid.ResourceEvent.loss("1"),), fluid.RecoveryPolicy())
    migrate_candidate = next(c for c in candidates if "migrate" in c.id)
    migrate_op = next(
        op for op in migrate_candidate.ops
        if (op.kind.value if hasattr(op.kind, "value") else op.kind) == fluid.OpKind.MIGRATE_PP_LAYERS.value
    )
    assert migrate_op.destructive is True
    assert migrate_op.compensating_op is not None
    inv = migrate_op.compensating_op
    inv_kind = inv.kind.value if hasattr(inv.kind, "value") else inv.kind
    assert inv_kind == fluid.OpKind.MIGRATE_PP_LAYERS.value
    # The inverse should restore the original assignment.
    assert inv.inputs["new_assignment"] == migrate_op.inputs["old_assignment"]


def test_propose_records_old_and_new_assignment_in_metadata():
    state = _pp_state(4)
    realization = PipelineParallelRealization(axis="pp", num_layers=8)
    candidates = realization.propose(state, (fluid.ResourceEvent.loss("1"),), fluid.RecoveryPolicy())
    migrate_candidate = next(c for c in candidates if "migrate" in c.id)
    md = migrate_candidate.metadata
    assert md["failed_rank"] == 1
    assert md["old_assignment"] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert md["new_assignment"] == [0, 0, 0, 2, 2, 2, 3, 3]
    assert md["moves"] >= 2  # at least 2 layers move from rank 1


def test_target_state_metadata_carries_new_assignment():
    state = _pp_state(4)
    realization = PipelineParallelRealization(axis="pp", num_layers=8)
    candidates = realization.propose(state, (fluid.ResourceEvent.loss("1"),), fluid.RecoveryPolicy())
    migrate_candidate = next(c for c in candidates if "migrate" in c.id)
    target_assignments = (migrate_candidate.state.metadata or {}).get("layer_assignments") or {}
    assert "pp" in target_assignments
    assert target_assignments["pp"] == [0, 0, 0, 2, 2, 2, 3, 3]


def test_target_state_mesh_drops_failed_rank():
    state = _pp_state(4)
    realization = PipelineParallelRealization(axis="pp", num_layers=8)
    candidates = realization.propose(state, (fluid.ResourceEvent.loss("1"),), fluid.RecoveryPolicy())
    migrate_candidate = next(c for c in candidates if "migrate" in c.id)
    new_mesh = migrate_candidate.state.mesh
    assert new_mesh.shape == (3,)
    assert "1" not in new_mesh.device_ids


def test_full_planner_certifies_pipeline_recovery():
    """End-to-end: the planner picks the migrate candidate when allowed,
    and every certificate check passes."""
    state = _pp_state(4)
    decision = fluid.recover(
        state,
        fluid.ResourceEvent.loss("1"),
        backend_features={"pipeline_p2p"},
    )
    assert decision.ok
    assert "pipeline_parallel:migrate" in decision.plan.id
    assert decision.plan.certificate.ok


def test_no_failures_emits_no_candidates():
    state = _pp_state(4)
    realization = PipelineParallelRealization(axis="pp", num_layers=8)
    candidates = realization.propose(
        state, (fluid.ResourceEvent.degrade("1", 0.5),), fluid.RecoveryPolicy()
    )
    # Degrade alone produces no PP candidates (no failed rank).
    assert candidates == ()


def test_uses_existing_layer_assignments_from_metadata():
    """Realization should respect pre-existing assignments rather than
    starting fresh."""
    state = _pp_state(4)
    custom = [0, 0, 0, 0, 1, 2, 2, 3]  # asymmetric custom layout
    state = replace(state, metadata={**state.metadata, "layer_assignments": {"pp": custom}})
    realization = PipelineParallelRealization(axis="pp", num_layers=8)
    candidates = realization.propose(state, (fluid.ResourceEvent.loss("1"),), fluid.RecoveryPolicy())
    migrate_candidate = next(c for c in candidates if "migrate" in c.id)
    assert migrate_candidate.metadata["old_assignment"] == custom
