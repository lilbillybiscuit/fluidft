"""Unit tests for the real `FSDPRealization`.

Verifies the live cross-mesh reshard candidate (5-op tuple, symmetric
compensating_op on RESHARD_DTENSOR, all certificates pass) and the
checkpoint-restore fallback. The actual cross-mesh DTensor reshard via
``reshard_dtensors_batched`` is exercised in the seam tests under
``tests/fluidft_seam/`` and is gated on ``torch.cuda.is_available()``.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

import fluidft as fluid
from fluidft.realization.base import FSDPRealization


def _fsdp_state(world_size: int = 4):
    policy = fluid.RecoveryPolicy()
    state = fluid.simple_dp_state(world_size, policy=policy)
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


def _hsdp_state(world_size: int = 4):
    policy = fluid.RecoveryPolicy()
    state = fluid.simple_dp_state(world_size, policy=policy)
    mesh = fluid.MeshSpec(
        name="train",
        axes=(
            fluid.AxisSpec("dp", 2, min_size=1),
            fluid.AxisSpec("fsdp", world_size // 2, min_size=1),
        ),
        device_ids=tuple(state.devices),
    )
    return replace(
        state,
        organization=fluid.Organization(meshes={"train": mesh}),
        realizations=(fluid.RealizationSpec("hsdp0", "hsdp", ("dp", "fsdp")),),
    )


# --- Live reshard candidate ---------------------------------------------------

def test_propose_emits_5_op_live_reshard_for_loss():
    state = _fsdp_state(4)
    realization = FSDPRealization(axis="fsdp")
    candidates = realization.propose(
        state, (fluid.ResourceEvent.loss("1"),), fluid.RecoveryPolicy()
    )
    live = [c for c in candidates if "live_reshard" in c.id]
    assert len(live) == 1
    candidate = live[0]
    op_kinds = [
        op.kind.value if hasattr(op.kind, "value") else op.kind for op in candidate.ops
    ]
    assert op_kinds == [
        fluid.OpKind.QUIESCE.value,
        fluid.OpKind.BUILD_DEVICE_MESH.value,
        fluid.OpKind.RESHARD_DTENSOR.value,
        fluid.OpKind.REBUILD_LOCAL_MODULES.value,
        fluid.OpKind.COMMIT_EPOCH.value,
    ]


def test_reshard_op_carries_symmetric_compensating_op():
    """RESHARD_DTENSOR's compensating_op must reshard back to source mesh —
    the round-trip C_TRANSACTIONAL now strictly enforces."""
    state = _fsdp_state(4)
    realization = FSDPRealization(axis="fsdp")
    candidates = realization.propose(
        state, (fluid.ResourceEvent.loss("1"),), fluid.RecoveryPolicy()
    )
    live = next(c for c in candidates if "live_reshard" in c.id)
    reshard_op = next(
        op for op in live.ops
        if (op.kind.value if hasattr(op.kind, "value") else op.kind)
        == fluid.OpKind.RESHARD_DTENSOR.value
    )
    assert reshard_op.destructive is True
    assert reshard_op.compensating_op is not None
    inv = reshard_op.compensating_op
    inv_kind = inv.kind.value if hasattr(inv.kind, "value") else inv.kind
    assert inv_kind == fluid.OpKind.RESHARD_DTENSOR.value
    # Source/target meshes must round-trip.
    assert inv.inputs["source_mesh"] == reshard_op.inputs["target_mesh"]
    assert inv.inputs["target_mesh"] == reshard_op.inputs["source_mesh"]


def test_target_state_drops_failed_rank():
    state = _fsdp_state(4)
    realization = FSDPRealization(axis="fsdp")
    candidates = realization.propose(
        state, (fluid.ResourceEvent.loss("1"),), fluid.RecoveryPolicy()
    )
    live = next(c for c in candidates if "live_reshard" in c.id)
    new_mesh = live.state.mesh
    assert new_mesh.shape == (3,)
    assert "1" not in new_mesh.device_ids


def test_required_backend_features_advertise_seam_dependency():
    """Live reshard depends on FSDP2 + the bridge-PG fork extension."""
    state = _fsdp_state(4)
    realization = FSDPRealization(axis="fsdp")
    candidates = realization.propose(
        state, (fluid.ResourceEvent.loss("1"),), fluid.RecoveryPolicy()
    )
    live = next(c for c in candidates if "live_reshard" in c.id)
    assert "fully_shard_dtensor" in live.required_backend_features
    assert "pytorch_bridge_pg" in live.required_backend_features


def test_full_planner_picks_live_reshard_when_supported():
    """When backend advertises both seam features, live reshard wins on cost."""
    state = _fsdp_state(4)
    decision = fluid.recover(
        state,
        fluid.ResourceEvent.loss("1"),
        backend_features={"fully_shard_dtensor", "pytorch_bridge_pg"},
    )
    assert decision.ok
    assert "fsdp:live_reshard" in decision.plan.id
    assert decision.plan.certificate.ok


def test_full_planner_falls_back_to_checkpoint_without_seam():
    """Without seam features the live candidate fails C_BACKEND_REALIZABLE
    and the planner falls back to the checkpoint-restore candidate."""
    state = _fsdp_state(4)
    decision = fluid.recover(state, fluid.ResourceEvent.loss("1"))
    # Either the planner picks the checkpoint fallback, or the global
    # checkpoint fallback. Both are valid; the live path is just not picked.
    assert "live_reshard" not in decision.plan.id


# --- Compensating op survives the strict _transactional check ----------------

def test_live_reshard_certifies_transactionally():
    """C_TRANSACTIONAL with the new round-trip check must pass."""
    from fluidft.planner.solver import _transactional

    state = _fsdp_state(4)
    realization = FSDPRealization(axis="fsdp")
    candidates = realization.propose(
        state, (fluid.ResourceEvent.loss("1"),), fluid.RecoveryPolicy()
    )
    live = next(c for c in candidates if "live_reshard" in c.id)
    ok, reason = _transactional(live)
    assert ok, f"FSDP live reshard fails transactional check: {reason}"


# --- HSDP variant ------------------------------------------------------------

def test_hsdp_propose_emits_live_reshard_on_shard_axis_loss():
    state = _hsdp_state(4)
    realization = FSDPRealization(axis="fsdp", kind="hsdp", replicated_axis="dp")
    candidates = realization.propose(
        state, (fluid.ResourceEvent.loss("1"),), fluid.RecoveryPolicy()
    )
    live = [c for c in candidates if "live_reshard" in c.id]
    assert len(live) == 1
    assert live[0].metadata["axis"] == "fsdp"


# --- Edge cases --------------------------------------------------------------

def test_no_failure_emits_no_candidates():
    state = _fsdp_state(4)
    realization = FSDPRealization(axis="fsdp")
    candidates = realization.propose(
        state, (fluid.ResourceEvent.degrade("1", 0.5),), fluid.RecoveryPolicy()
    )
    # Degrade alone produces no FSDP candidates (no failed rank).
    assert candidates == ()


def test_single_rank_axis_emits_no_candidates():
    """An FSDP axis of size 1 has nothing to reshard."""
    state = _fsdp_state(1)
    realization = FSDPRealization(axis="fsdp")
    candidates = realization.propose(
        state, (fluid.ResourceEvent.loss("0"),), fluid.RecoveryPolicy()
    )
    assert candidates == ()


def test_axis_not_in_mesh_emits_no_candidates():
    state = _fsdp_state(4)
    realization = FSDPRealization(axis="nonexistent_axis")
    candidates = realization.propose(
        state, (fluid.ResourceEvent.loss("1"),), fluid.RecoveryPolicy()
    )
    assert candidates == ()


def test_factory_helper_returns_real_fsdp_realization():
    """`fluid.FSDPParallel(...)` now returns an FSDPRealization, not a
    PlanningOnlyRealization. This is the load-bearing fact for users."""
    realization = fluid.FSDPParallel(axis="fsdp")
    assert isinstance(realization, FSDPRealization)
    assert realization.kind == "fsdp"
