from __future__ import annotations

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
