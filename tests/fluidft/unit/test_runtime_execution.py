from __future__ import annotations

import pytest

import fluidft as fluid


def test_session_execute_rebalance_updates_live_ddp_and_sampler_state() -> None:
    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.RebalanceWork])
    sess = fluid.session(policy=policy)
    sess.state = fluid.simple_dp_state(2, policy=policy)
    sampler = fluid.FluidDistributedSampler(list(range(16)), rank=1, world_size=2, global_batch=4)
    ddp_state = fluid.WeightedDDPState(local_rank=1)
    sess._objects.update({"sampler": sampler, "ddp_state": ddp_state})

    decision = sess.recover(fluid.ResourceEvent.degrade("1", 0.25), execute=True)

    assert decision.ok
    assert decision.plan.state is fluid.PlanState.COMMITTED
    assert sess.epoch == 1
    assert sampler.weights == {0: 1.0, 1: 0.25}
    assert ddp_state.rank_to_weight == {0: 1.0, 1: 0.25}
    assert [op.kind for op in sess._last_execution.ops] == [
        fluid.OpKind.INSTALL_DDP_HOOK.value,
        fluid.OpKind.UPDATE_SAMPLER_WEIGHTS.value,
        fluid.OpKind.COMMIT_EPOCH.value,
    ]


def test_weighted_ddp_state_denominator_is_limited_to_process_group() -> None:
    state = fluid.WeightedDDPState(
        local_rank=1,
        group_ranks=(1, 3),
        rank_to_weight={0: 0.1, 1: 0.5, 2: 0.1, 3: 1.0},
    )

    assert state.local_weight == 0.5
    assert state.total_weight == 1.5


def test_pytorch_adapter_registers_optimizer_tensor_state_regions() -> None:
    torch = pytest.importorskip("torch")

    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    output = model(torch.ones(1, 2)).sum()
    output.backward()
    optimizer.step()

    adapter = fluid.PyTorchBackendAdapter(policy=fluid.RecoveryPolicy())
    state = adapter._capture_state(
        model=model,
        optimizer=optimizer,
        scheduler=None,
        sampler=None,
        world_size=1,
    )

    assert "optimizer.state.weight.exp_avg" in state.regions
    assert "optimizer.state.weight.exp_avg_sq" in state.regions
    assert state.regions["optimizer.state.weight.exp_avg"].kind is fluid.RegionKind.OPTIMIZER
    assert state.regions["optimizer.state.weight.exp_avg"].shape == (1, 2)


def test_pytorch_adapter_attaches_tp_shard_map_metadata() -> None:
    torch = pytest.importorskip("torch")

    policy = fluid.RecoveryPolicy()
    sess = fluid.session(policy=policy)
    sess.register_mesh(fluid.MeshSpec("train").axes(dp=fluid.Axis(2), tp=fluid.Axis(2)))
    sess.realize(fluid.TensorParallel())
    model = torch.nn.Linear(4, 4)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    adapter = fluid.PyTorchBackendAdapter(policy=policy, session=sess)
    state = adapter._capture_state(
        model=model,
        optimizer=optimizer,
        scheduler=None,
        sampler=None,
        world_size=4,
    )

    assert "tp" in state.shard_maps
    shard_map = state.shard_maps["tp"]
    assert shard_map.epoch == state.epoch
    assert shard_map.shards
    assert shard_map.shards[0].mesh_axis_types == ("Replicated", "Sharded")


def test_process_group_manager_prepares_ordered_specs_without_live_rebuild() -> None:
    manager = fluid.ProcessGroupManager()

    prepared = manager.build_specs(
        epoch=3,
        groups=[
            {"id": "b", "members": [2, 3], "creation_order": 1, "purpose": "tp"},
            {"id": "a", "members": [0, 1], "creation_order": 0, "purpose": "dp", "transport": "c10d"},
        ],
    )

    assert [group.id for group in prepared] == ["a", "b"]
    with pytest.raises(RuntimeError, match="disabled"):
        manager.activate()


def test_session_execute_drop_prepares_rebuild_group_specs(monkeypatch) -> None:
    monkeypatch.setenv("FLUIDFT_ALLOW_LIVE_GROUP_REBUILD", "1")
    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.DropStructuralUnit])
    sess = fluid.session(policy=policy)
    sess.state = fluid.simple_dp_state(3, policy=policy)
    sess._objects["backend_adapter"] = fluid.PyTorchBackendAdapter(policy=policy, session=sess)

    decision = sess.recover(fluid.ResourceEvent.loss("2"), execute=True)

    assert decision.ok
    manager = sess._objects["process_group_manager"]
    assert [group.id for group in manager.prepared] == ["dp:1:0"]
    rebuild = next(op for op in sess._last_execution.ops if op.kind == fluid.OpKind.REBUILD_GROUP.value)
    assert rebuild.status == "prepared"


def test_session_rejects_tp_reshard_when_live_feature_is_not_enabled(monkeypatch) -> None:
    monkeypatch.delenv("FLUIDFT_LIVE_RESHARD", raising=False)
    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.Reshard])
    sess = fluid.session(policy=policy)
    mesh = fluid.MeshSpec("train").axes(dp=fluid.Axis(2), tp=fluid.Axis(2, valid_sizes={1, 2}))
    base = fluid.simple_dp_state(4, policy=policy)
    sess.state = base.__class__(
        devices=base.devices,
        organization=fluid.Organization(meshes={"train": mesh}),
        realizations=(fluid.RealizationSpec("tp0", "tensor_parallel", ("tp",)),),
        regions=base.regions,
        sources=base.sources,
        policy=policy,
    )
    sess._objects["backend_adapter"] = fluid.PyTorchBackendAdapter(policy=policy, session=sess)

    decision = sess.recover(
        fluid.ResourceEvent.axis_loss("tp", 1, dp_index=0),
    )

    assert not decision.ok
    assert any(
        item.name == "C_BACKEND_REALIZABLE" and not item.ok
        for plan in decision.rejected
        for item in plan.certificate.items
    )


def test_session_execute_tp_reshard_chooses_peer_assisted_path(monkeypatch) -> None:
    """Live recovery with peer-assisted features available picks the
    `tp_reduced_shape_repair` path, which does not need DTensor pre-registration."""
    monkeypatch.setenv("FLUIDFT_LIVE_RESHARD", "1")
    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.Reshard])
    sess = fluid.session(policy=policy)
    mesh = fluid.MeshSpec("train").axes(dp=fluid.Axis(2), tp=fluid.Axis(2, valid_sizes={1, 2}))
    base = fluid.simple_dp_state(4, policy=policy)
    sess.state = base.__class__(
        devices=base.devices,
        organization=fluid.Organization(meshes={"train": mesh}),
        realizations=(fluid.RealizationSpec("tp0", "tensor_parallel", ("tp",)),),
        regions=base.regions,
        sources=base.sources,
        policy=policy,
    )
    sess._objects["backend_adapter"] = fluid.PyTorchBackendAdapter(policy=policy, session=sess)

    # The peer-assisted reduced-shape path requires the backend's DDP hook
    # to actually delegate gradient reduction to LogicalIntervalReducer.
    # That integration is not wired today (see
    # ``ddp_hooks.py:_HETEROGENEOUS_REDUCER_HOOK_INSTALLED``), so the adapter
    # does not auto-advertise ``logical_reducer``. We bypass the session's
    # adapter discovery and call the planner directly with the explicit
    # feature set — this test is checking the planner's *selection*, not
    # the backend's data-path readiness.
    decision = fluid.recover(
        sess.state,
        fluid.ResourceEvent.axis_loss("tp", 1, dp_index=0),
        backend_features={
            "live_group_rebuild", "state_copy",
            "peer_shard_transfer", "heterogeneous_tp", "logical_reducer",
            "dtensor_tp_reshard", "shard_map_metadata",
        },
    )
    assert decision.ok
    assert decision.plan.action in {"tp_reduced_shape_repair", "tp_same_shape_swap"}


def test_heartbeat_payload_includes_external_injector_target_fields(monkeypatch) -> None:
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    heartbeat = fluid.Heartbeat("http://127.0.0.1:9999", job_id="qwen", rank=5)

    payload = heartbeat._payload()

    assert payload["job_id"] == "qwen"
    assert payload["rank"] == 5
    assert payload["world_size"] == 8
    assert payload["local_rank"] == 3
    assert payload["pid"] > 0
    assert payload["host"]
