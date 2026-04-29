from __future__ import annotations

from dataclasses import replace

import fluidft as fluid


def test_policy_aliases_and_yaml(tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text(
        """
policy:
  preserve:
    params: exact
    rng: replayable
  allow:
    - rebalance_work
    - restore_checkpoint
  objective:
    rollback: 10
    recovery_time: 2
"""
    )
    policy = fluid.RecoveryPolicy.from_yaml(path)
    assert policy.allows("rebalance")
    assert policy.allows(fluid.Allow.RestoreCheckpoint)
    assert policy.objective.rollback == 10


def test_mesh_builder_keeps_axis_names_separate_from_realizations():
    mesh = fluid.MeshSpec("train").axes(dp=fluid.Axis(2), tp=fluid.Axis(4))
    assert mesh.shape == (2, 4)
    assert mesh.axis_names == ("dp", "tp")
    tp = fluid.TensorParallel(axis="tp", placements={"weight": fluid.Shard(dim=1)})
    assert tp.kind == "tensor_parallel"
    assert tp.axes == ("tp",)
    assert tp.params["placements"]["weight"] == fluid.Shard(dim=1)


def test_rebalance_degraded_rank_is_executable_offline():
    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.RebalanceWork])
    state = fluid.simple_dp_state(2, policy=policy)
    decision = fluid.recover(state, fluid.ResourceEvent.degrade("1", 0.25))
    assert decision.ok
    assert decision.plan.action == "rebalance_work"
    assert decision.plan.metadata["rank_weights"]["1"] == 0.25
    assert decision.plan.certificate.ok


def test_loss_fails_closed_without_backend_or_checkpoint():
    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.DropStructuralUnit, fluid.Allow.RestoreCheckpoint])
    state = fluid.simple_dp_state(2, policy=policy)
    decision = fluid.recover(state, fluid.ResourceEvent.loss("1"))
    assert not decision.ok
    assert decision.plan.action == "fail_closed"


def test_loss_can_drop_when_backend_feature_is_enabled():
    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.DropStructuralUnit])
    state = fluid.simple_dp_state(2, policy=policy)
    decision = fluid.recover(
        state,
        fluid.ResourceEvent.loss("1"),
        backend_features={"live_group_rebuild"},
    )
    assert decision.ok
    assert decision.plan.action == "drop_structural_unit"
    assert decision.plan.target_state.mesh.shape == (1,)


def test_sampler_weights_are_serializable():
    sampler = fluid.FluidDistributedSampler(
        dataset=list(range(16)),
        rank=1,
        world_size=2,
        global_batch=4,
    )
    sampler.set_rank_weights({0: 1.0, 1: 0.0})
    state = sampler.state_dict()
    sampler.load_state_dict(state)
    assert sampler.local_batch_size() == 0


def test_sampler_fixed_microbatch_mode_is_serializable():
    sampler = fluid.FluidDistributedSampler(
        dataset=list(range(32)),
        rank=1,
        world_size=2,
        global_batch=4,
        batch_mode="fixed_micro",
    )
    sampler.set_rank_weights({0: 1.0, 1: 0.0})
    assert sampler.local_batch_size() == 4
    state = sampler.state_dict()
    restored = fluid.FluidDistributedSampler(list(range(32)), rank=1, world_size=2, global_batch=1)
    restored.load_state_dict(state)
    assert restored.batch_mode == "fixed_micro"
    assert restored.global_batch == 4


def test_severe_degrade_can_bypass_unit():
    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.BypassUnit], bypass_alpha_threshold=0.2)
    state = fluid.simple_dp_state(2, policy=policy)
    decision = fluid.recover(state, fluid.ResourceEvent.degrade("1", 0.1))
    assert decision.ok
    assert decision.plan.action == "bypass_unit"
    assert decision.plan.metadata["rank_weights"]["1"] == 0.0


def test_join_can_be_held_as_spare_by_admission_policy():
    policy = fluid.RecoveryPolicy(
        allow=[fluid.Allow.AdmitUnit],
        admission=fluid.AdmissionPolicy(fluid.AdmissionMode.HOLD_AS_SPARE),
    )
    state = fluid.simple_dp_state(2, policy=policy)
    decision = fluid.recover(
        state,
        fluid.ResourceEvent("join:2", fluid.EventKind.JOIN, "2"),
    )
    assert decision.ok
    assert decision.plan.action == "admit_unit"
    assert decision.plan.metadata["held_as_spare"] == ("2",)


def test_committed_checkpoint_fallback_after_live_state_unavailable():
    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.RestoreCheckpoint])
    state = fluid.simple_dp_state(2, policy=policy)
    state = replace(
        state,
        sources=fluid.SourceTable({}),
        checkpoints=fluid.CheckpointRegistry(
            (
                fluid.CheckpointRecord(
                    "ckpt-10",
                    "/tmp/ckpt-10",
                    step=10,
                    status=fluid.CheckpointStatus.COMMITTED,
                ),
            )
        ),
    )
    decision = fluid.recover(state, fluid.ResourceEvent.loss("1"))
    assert decision.ok
    assert decision.plan.action == "restore_checkpoint"
    assert decision.plan.metadata["checkpoint_id"] == "ckpt-10"
