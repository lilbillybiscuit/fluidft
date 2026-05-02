from __future__ import annotations

import pytest

import fluidft as fluid


@pytest.mark.parametrize(
    ("alpha", "expected_action", "expected_weight"),
    [
        (0.5, "rebalance_work", 0.5),
    ],
)
def test_degraded_rank_rebalances_or_bypasses(alpha, expected_action, expected_weight):
    policy = fluid.RecoveryPolicy(
        allow=[fluid.Allow.RebalanceWork, fluid.Allow.BypassUnit],
        bypass_alpha_threshold=0.2,
    )
    state = fluid.simple_dp_state(2, policy=policy)

    decision = fluid.recover(state, fluid.ResourceEvent.degrade("1", alpha))

    assert decision.ok
    assert decision.plan.action == expected_action
    assert decision.plan.metadata["rank_weights"]["1"] == expected_weight


def test_severe_degraded_rank_can_be_bypassed_when_policy_selects_bypass():
    policy = fluid.RecoveryPolicy(
        allow=[fluid.Allow.BypassUnit],
        bypass_alpha_threshold=0.2,
    )
    state = fluid.simple_dp_state(2, policy=policy)

    decision = fluid.recover(state, fluid.ResourceEvent.degrade("1", 0.1))

    assert decision.ok
    assert decision.plan.action == "bypass_unit"
    assert decision.plan.metadata["rank_weights"]["1"] == 0.0


def test_loss_fails_closed_without_backend_feature_or_checkpoint():
    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.DropStructuralUnit, fluid.Allow.RestoreCheckpoint])
    state = fluid.simple_dp_state(2, policy=policy)

    decision = fluid.recover(state, fluid.ResourceEvent.loss("1"))

    assert not decision.ok
    assert decision.plan.action == "fail_closed"
    assert any(item.name == "C_BACKEND_REALIZABLE" and not item.ok for item in decision.rejected[0].certificate.items)


def test_loss_can_drop_unit_when_live_group_rebuild_is_available():
    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.DropStructuralUnit])
    state = fluid.simple_dp_state(3, policy=policy)

    decision = fluid.recover(
        state,
        fluid.ResourceEvent.loss("2"),
        backend_features={"live_group_rebuild"},
    )

    assert decision.ok
    assert decision.plan.action == "drop_structural_unit"
    assert decision.plan.target_state.mesh.shape == (2,)
    assert "2" not in decision.plan.target_state.mesh.device_ids


def test_multiaxis_loss_drops_full_dp_replica_not_single_tp_rank():
    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.DropStructuralUnit])
    mesh = fluid.MeshSpec("train").axes(dp=fluid.Axis(2), tp=fluid.Axis(4))
    state = fluid.simple_dp_state(8, policy=policy)
    state = state.__class__(
        devices=state.devices,
        organization=fluid.Organization(meshes={"train": mesh}),
        realizations=(
            fluid.RealizationSpec("dp0", "data_parallel", ("dp",)),
            fluid.RealizationSpec("tp0", "tensor_parallel", ("tp",)),
        ),
        regions=state.regions,
        sources=state.sources,
        policy=policy,
    )

    decision = fluid.recover(
        state,
        fluid.ResourceEvent.loss("3"),
        backend_features={"live_group_rebuild"},
    )

    assert decision.ok
    assert decision.plan.action == "drop_structural_unit"
    assert decision.plan.target_state.mesh.shape == (1, 4)
    assert decision.plan.target_state.mesh.device_ids == ("4", "5", "6", "7")
    assert decision.plan.metadata["dropped"] == ("0", "1", "2", "3")
    assert decision.plan.metadata["dropped_axis_values"] == (0,)
    assert all(not decision.plan.target_state.devices[str(rank)].active_like for rank in range(4))


@pytest.mark.parametrize(
    ("failed_axis", "axis_index", "dp_index", "expected_dropped"),
    [
        ("dp", 0, None, ("0", "1", "2", "3")),
        ("tp", 1, 1, ("4", "5", "6", "7")),
        ("pp", 0, 1, ("4", "5", "6", "7")),
        ("cp", 0, 1, ("4", "5", "6", "7")),
        ("ep", 0, 1, ("4", "5", "6", "7")),
    ],
)
def test_axis_loss_events_drop_affected_dp_replica(
    failed_axis,
    axis_index,
    dp_index,
    expected_dropped,
):
    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.DropStructuralUnit])
    mesh = fluid.MeshSpec("train").axes(
        dp=fluid.Axis(2),
        tp=fluid.Axis(2),
        pp=fluid.Axis(2),
        cp=fluid.Axis(1),
        ep=fluid.Axis(1),
    )
    state = fluid.simple_dp_state(8, policy=policy)
    state = state.__class__(
        devices=state.devices,
        organization=fluid.Organization(meshes={"train": mesh}),
        realizations=(
            fluid.RealizationSpec("dp0", "data_parallel", ("dp",)),
            fluid.RealizationSpec("tp0", "tensor_parallel", ("tp",)),
            fluid.RealizationSpec("pp0", "pipeline_parallel", ("pp",)),
            fluid.RealizationSpec("cp0", "context_parallel", ("cp",)),
            fluid.RealizationSpec("ep0", "expert_parallel", ("ep",)),
        ),
        regions=state.regions,
        sources=state.sources,
        policy=policy,
    )

    event = fluid.ResourceEvent.axis_loss(failed_axis, axis_index, dp_index=dp_index)
    decision = fluid.recover(state, event, backend_features={"live_group_rebuild"})

    assert decision.ok
    assert decision.plan.action == "drop_structural_unit"
    assert decision.plan.target_state.mesh.shape == (1, 2, 2, 1, 1)
    assert decision.plan.metadata["dropped"] == expected_dropped
    assert decision.plan.metadata["axis_failures"][0]["axis"] == failed_axis
    assert all(
        not decision.plan.target_state.devices[rank].active_like
        for rank in expected_dropped
    )


def test_unscoped_global_axis_loss_fails_live_when_it_hits_all_dp_replicas():
    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.DropStructuralUnit])
    mesh = fluid.MeshSpec("train").axes(dp=fluid.Axis(2), tp=fluid.Axis(2))
    state = fluid.simple_dp_state(4, policy=policy)
    state = state.__class__(
        devices=state.devices,
        organization=fluid.Organization(meshes={"train": mesh}),
        realizations=(
            fluid.RealizationSpec("dp0", "data_parallel", ("dp",)),
            fluid.RealizationSpec("tp0", "tensor_parallel", ("tp",)),
        ),
        regions=state.regions,
        sources=state.sources,
        policy=policy,
    )

    decision = fluid.recover(
        state,
        fluid.ResourceEvent.axis_loss("tp", 1),
        backend_features={"live_group_rebuild"},
    )

    assert not decision.ok
    assert decision.plan.action == "fail_closed"


def test_join_is_held_as_spare_until_admission_bundle_is_complete():
    policy = fluid.RecoveryPolicy(
        allow=[fluid.Allow.AdmitUnit],
        admission=fluid.BundleAdmission(unit="replica", bundle_size=2),
    )
    state = fluid.simple_dp_state(2, policy=policy)

    decision = fluid.recover(state, fluid.ResourceEvent("join:2", fluid.EventKind.JOIN, "2"))

    assert decision.ok
    assert decision.plan.action == "admit_unit"
    assert decision.plan.metadata["admitted"] == ()
    assert decision.plan.metadata["held_as_spare"] == ("2",)


def test_dtensor_tp_reshard_builds_live_shard_transfer_plan():
    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.Reshard])
    mesh = fluid.MeshSpec("train").axes(dp=fluid.Axis(2), tp=fluid.Axis(4, valid_sizes={1, 2, 3, 4}))
    state = fluid.simple_dp_state(8, policy=policy)
    state = state.__class__(
        devices=state.devices,
        organization=fluid.Organization(meshes={"train": mesh}),
        realizations=(fluid.RealizationSpec("tp0", "tensor_parallel", ("tp",)),),
        regions=state.regions,
        sources=state.sources,
        policy=policy,
    )

    decision = fluid.recover(
        state,
        fluid.ResourceEvent.axis_loss("tp", 3, dp_index=0),
        backend_features={"dtensor_tp_reshard", "shard_map_metadata"},
    )

    assert decision.ok
    assert decision.plan.action == "reshard"
    assert decision.plan.metadata["planning_only"] is False
    assert decision.plan.metadata["target_size"] == 3
    assert any(op.kind == fluid.OpKind.RESHARD_DTENSOR for op in decision.plan.ops)
    assert decision.plan.metadata["transfer_plan"]["fallback_required"] is False


def test_sampler_fixed_global_and_fixed_micro_modes_are_serializable():
    fixed_global = fluid.FluidDistributedSampler(
        dataset=list(range(32)),
        rank=1,
        world_size=2,
        global_batch=8,
    )
    fixed_global.set_rank_weights({0: 1.0, 1: 0.0})
    assert fixed_global.local_batch_size() == 0

    fixed_micro = fluid.FluidDistributedSampler(
        dataset=list(range(32)),
        rank=1,
        world_size=2,
        global_batch=4,
        batch_mode="fixed_micro",
    )
    fixed_micro.set_rank_weights({0: 1.0, 1: 0.0})
    state = fixed_micro.state_dict()

    restored = fluid.FluidDistributedSampler(list(range(32)), rank=1, world_size=2, global_batch=1)
    restored.load_state_dict(state)

    assert restored.batch_mode == "fixed_micro"
    assert restored.global_batch == 4
    assert restored.local_batch_size() == 4
    assert list(restored) == []


def test_weighted_ddp_state_round_trips_without_process_group():
    state = fluid.WeightedDDPState(
        process_group=None,
        rank_to_weight={0: 1.0, 1: 0.25},
        local_rank=1,
    )
    payload = state.state_dict()
    restored = fluid.WeightedDDPState(process_group=None)
    restored.load_state_dict(payload)

    assert restored.rank_to_weight == {0: 1.0, 1: 0.25}
    assert restored.local_weight == 0.25
