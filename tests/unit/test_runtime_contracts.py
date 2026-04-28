from __future__ import annotations

from fluidft.backend.runtime import (
    BoundaryPhase,
    FrameworkCapabilities,
    LayoutPlan,
    RecoveryEvent,
    TensorLayoutChange,
)
from fluidft.backend.torch.backend import PyTorchBackend


def test_boundary_phase_replay_safety():
    assert BoundaryPhase.READY.rollback_safe
    assert BoundaryPhase.FORWARD.rollback_safe
    assert BoundaryPhase.BACKWARD.rollback_safe
    assert not BoundaryPhase.OPTIMIZER_STEP.rollback_safe
    assert not BoundaryPhase.COMMITTED.rollback_safe


def test_recovery_event_defaults_safe_to_replay_from_phase():
    event = RecoveryEvent(
        kind="collective_failed",
        phase=BoundaryPhase.BACKWARD,
        boundary_id="step-10",
        failed_ranks=(3,),
        collective_id="bucket-4",
    )

    assert event.safe_to_replay is True
    assert event.failed_ranks == (3,)


def test_layout_plan_records_tensor_and_optimizer_changes():
    plan = LayoutPlan(
        transition="shrink",
        old_mesh="dp=2,tp=4",
        new_mesh="dp=2,tp=3",
        survivor_ranks=(0, 1, 2, 4, 5, 6),
        tensor_changes=(
            TensorLayoutChange(
                fqn="layers.0.mlp.weight",
                old_placement="Shard(tp,4)",
                new_placement="Shard(tp,3)",
            ),
        ),
        required_collectives=("gather_to_common_shape", "scatter_shards"),
    )

    assert plan.tensor_changes[0].optimizer_rule == "reshard"
    assert plan.required_collectives == ("gather_to_common_shape", "scatter_shards")


def test_framework_capabilities_are_plain_data():
    caps = FrameworkCapabilities(name="test", survivor_pg_rebuild=True)
    assert caps.name == "test"
    assert caps.survivor_pg_rebuild
    assert not caps.mid_collective_abort


def test_pytorch_backend_capabilities_match_current_runtime():
    default_caps = PyTorchBackend().capabilities
    survivor_caps = PyTorchBackend(survivor_rebuild=True).capabilities

    assert default_caps.name == "pytorch"
    assert not default_caps.survivor_pg_rebuild
    assert not default_caps.ddp_rebind
    assert survivor_caps.survivor_pg_rebuild
    assert not survivor_caps.mid_collective_abort
    assert survivor_caps.ddp_rebind
