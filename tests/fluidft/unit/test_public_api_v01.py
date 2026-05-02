from __future__ import annotations

from dataclasses import replace

import fluidft as fluid


def test_python_policy_normalizes_handoff_v01_contract() -> None:
    policy = fluid.RecoveryPolicy(
        preserve=[
            fluid.Exact("params"),
            fluid.Exact("optimizer"),
            fluid.Replayable("sampler"),
            fluid.Recompute("activations"),
        ],
        allow=[
            fluid.Allow.RebalanceWork,
            "drop_replica",
            "join",
            "checkpoint_restore",
        ],
        admission=fluid.BundleAdmission(unit="replica", bundle_size=2),
        propagation=fluid.PreferLocalThenScopedThenCohort(max_fragments=3),
        objective=fluid.Minimize(rollback=10.0, recovery_time=2.0),
        fallback=fluid.LatestCommittedCheckpoint(),
    )

    assert policy.preserve["params"] is fluid.PreservationMode.EXACT
    assert policy.preserve["sampler"] is fluid.PreservationMode.REPLAYABLE
    assert policy.allows(fluid.RepairKind.DROP_STRUCTURAL_UNIT)
    assert policy.allows(fluid.RepairKind.ADMIT_UNIT)
    assert policy.allows(fluid.RepairKind.RESTORE_CHECKPOINT)
    assert policy.admission.mode is fluid.AdmissionMode.BUNDLE
    assert policy.admission.unit == "replica"
    assert policy.admission.bundle_size == 2
    assert policy.propagation.order == (
        fluid.PropagationMode.LOCAL,
        fluid.PropagationMode.SCOPED,
        fluid.PropagationMode.COHORT,
    )
    assert policy.fallback.type == "latest_committed_checkpoint"


def test_policy_yaml_loads_without_legacy_transition_semantics(tmp_path) -> None:
    policy_file = tmp_path / "policy.yaml"
    policy_file.write_text(
        """
policy:
  preserve:
    params: exact
    optimizer: exact
    rng: replayable
    sampler: replayable
    activations: recompute
  allow:
    - rebalance
    - bypass_unit
    - drop_structural_unit
    - join
    - restore_checkpoint
  admission:
    mode: bundle
    unit: replica
    bundle_size: 2
  propagation:
    order: [local, scoped, cohort]
    max_fragments: 2
  objective:
    rollback: 11
    recovery_time: 3
  fallback:
    type: latest_committed_checkpoint
""",
        encoding="utf-8",
    )

    policy = fluid.RecoveryPolicy.from_yaml(policy_file)

    assert policy.preserve["activations"] is fluid.PreservationMode.RECOMPUTE
    assert policy.allow == {
        fluid.RepairKind.REBALANCE_WORK.value,
        fluid.RepairKind.BYPASS_UNIT.value,
        fluid.RepairKind.DROP_STRUCTURAL_UNIT.value,
        fluid.RepairKind.ADMIT_UNIT.value,
        fluid.RepairKind.RESTORE_CHECKPOINT.value,
    }
    assert policy.admission == fluid.AdmissionPolicy(
        mode=fluid.AdmissionMode.BUNDLE,
        unit="replica",
        bundle_size=2,
    )
    assert policy.propagation.max_fragments == 2
    assert policy.objective.rollback == 11.0
    assert policy.objective.recovery_time == 3.0


def test_mesh_axes_are_named_public_handles_not_legacy_axis_classes() -> None:
    mesh = fluid.MeshSpec("train").axes(
        dp=fluid.Axis(2, min_size=1),
        tp=fluid.Axis(4, min_size=2, valid_sizes={2, 4}),
        pp=2,
    )

    assert mesh.name == "train"
    assert mesh.axis_names == ("dp", "tp", "pp")
    assert mesh.shape == (2, 4, 2)
    assert mesh.axis("tp").candidates_below() == (2,)
    assert mesh.device_ids == tuple(str(rank) for rank in range(16))


def test_realization_registration_keeps_complex_axes_planning_only() -> None:
    policy = fluid.RecoveryPolicy(allow=["reshard", "restore_checkpoint"])
    state = _mesh_state(
        world_size=4,
        axes=(fluid.AxisSpec("dp", 2), fluid.AxisSpec("tp", 2, min_size=1)),
        realizations=(
            fluid.RealizationSpec("dp0", "data_parallel", ("dp",)),
            fluid.RealizationSpec("tp0", "tensor_parallel", ("tp",)),
        ),
        policy=policy,
        checkpoint=fluid.CheckpointRecord(
            "ckpt-7",
            "/checkpoints/ckpt-7",
            step=7,
            epoch=2,
            status=fluid.CheckpointStatus.COMMITTED,
        ),
    )

    decision = fluid.recover(state, fluid.ResourceEvent.loss("1"), policy=policy)

    assert decision.ok
    assert decision.plan.id == "checkpoint:fallback"
    assert any(
        plan.id == "tensor_parallel:reshard:tp:1"
        and plan.metadata["planning_only"] is True
        for plan in decision.rejected
    )


def test_fsdp_and_hsdp_realizations_are_registered() -> None:
    """FSDP/HSDP now use the real ``FSDPRealization`` (live cross-mesh
    reshard) plus a checkpoint fallback. Registration test: both kinds
    show up as candidates of *some* shape (live or restore)."""
    policy = fluid.RecoveryPolicy(allow=["reshard", "restore_checkpoint", "drop_structural_unit"])
    state = _mesh_state(
        world_size=4,
        axes=(fluid.AxisSpec("dp", 2), fluid.AxisSpec("fsdp", 2, min_size=1)),
        realizations=(
            fluid.RealizationSpec("dp0", "data_parallel", ("dp",)),
            fluid.RealizationSpec("fsdp0", "fsdp", ("fsdp",)),
            fluid.RealizationSpec("hsdp0", "hsdp", ("dp", "fsdp")),
        ),
        policy=policy,
        checkpoint=fluid.CheckpointRecord(
            "ckpt-7",
            "/checkpoints/ckpt-7",
            step=7,
            epoch=2,
            status=fluid.CheckpointStatus.COMMITTED,
        ),
    )

    assert fluid.FSDPParallel(axis="fsdp").kind == "fsdp"
    assert fluid.HSDPParallel(replica_axis="dp", shard_axis="fsdp").axes == ("dp", "fsdp")

    decision = fluid.recover(state, fluid.ResourceEvent.loss("1"), policy=policy)
    assert decision.ok

    all_plans = list(decision.candidates) + list(decision.rejected) + [decision.plan]
    fsdp_plans = [p for p in all_plans if p.id.startswith("fsdp:")]
    hsdp_plans = [p for p in all_plans if p.id.startswith("hsdp:")]
    assert fsdp_plans, "FSDPRealization produced no candidates"
    assert hsdp_plans, "HSDPRealization produced no candidates"
    # Live reshard or checkpoint restore — both shapes are acceptable.
    assert any("live_reshard" in p.id or "restore" in p.id for p in fsdp_plans)
    assert any("live_reshard" in p.id or "restore" in p.id for p in hsdp_plans)


def test_degrade_loss_join_and_checkpoint_fallback_planner_outcomes() -> None:
    degrade_policy = fluid.RecoveryPolicy(allow=["rebalance_work"])
    degrade_state = fluid.simple_dp_state(4, policy=degrade_policy)
    degrade = fluid.recover(
        degrade_state,
        fluid.ResourceEvent.degrade("1", 0.4),
        policy=degrade_policy,
    )
    assert degrade.ok
    assert degrade.plan.action == fluid.RepairKind.REBALANCE_WORK.value
    assert degrade.plan.metadata["rank_weights"]["1"] == 0.4

    loss_policy = fluid.RecoveryPolicy(allow=["drop_structural_unit"], min_axes={"dp": 2})
    loss_state = fluid.simple_dp_state(4, policy=loss_policy)
    loss = fluid.recover(
        loss_state,
        fluid.ResourceEvent.loss("2"),
        policy=loss_policy,
        backend_features={"live_group_rebuild"},
    )
    assert loss.ok
    assert loss.plan.action == fluid.RepairKind.DROP_STRUCTURAL_UNIT.value
    assert loss.plan.target_state.mesh.shape == (3,)
    assert "2" not in loss.plan.target_state.mesh.device_ids

    join_policy = fluid.RecoveryPolicy(
        allow=["join"],
        admission=fluid.AdmissionPolicy(fluid.AdmissionMode.HOLD_AS_SPARE),
    )
    join_state = fluid.simple_dp_state(2, policy=join_policy)
    join_state = replace(
        join_state,
        devices={
            **join_state.devices,
            "2": fluid.Device(
                "2",
                "localhost",
                state=fluid.DeviceState.SPARE,
                global_rank=2,
                local_rank=2,
                memory_bytes=16 * 1024**3,
            ),
        },
    )
    join = fluid.recover(
        join_state,
        fluid.ResourceEvent("join:2", "join", "2"),
        policy=join_policy,
    )
    assert join.ok
    assert join.plan.id == "dp:hold_join_as_spare"
    assert join.plan.metadata["held_as_spare"] == ("2",)

    fallback_policy = fluid.RecoveryPolicy(
        allow=["drop_structural_unit", "restore_checkpoint"],
        min_axes={"dp": 4},
    )
    fallback_state = replace(
        fluid.simple_dp_state(4, policy=fallback_policy),
        checkpoints=fluid.CheckpointRegistry(
            (
                fluid.CheckpointRecord(
                    "staged",
                    "/checkpoints/staged",
                    step=9,
                    status=fluid.CheckpointStatus.STAGED,
                ),
                fluid.CheckpointRecord(
                    "committed",
                    "/checkpoints/committed",
                    step=8,
                    status=fluid.CheckpointStatus.COMMITTED,
                ),
            )
        ),
    )
    fallback = fluid.recover(
        fallback_state,
        fluid.ResourceEvent.loss("3"),
        policy=fallback_policy,
    )
    assert fallback.ok
    assert fallback.plan.id == "checkpoint:fallback"
    assert fallback.plan.metadata == {
        "checkpoint_id": "committed",
        "checkpoint_committed": True,
    }


def test_sampler_modes_and_weighted_ddp_state_are_serializable() -> None:
    dataset = range(12)
    fixed_global = fluid.FluidDistributedSampler(
        dataset,
        rank=1,
        world_size=3,
        global_batch=6,
        batch_mode="fixed_global",
    )
    fixed_global.set_rank_weights({0: 1.0, 1: 2.0, 2: 0.0})

    assert fixed_global.local_batch_size() == 4
    assert list(fixed_global) == [2, 3, 4, 5, 8, 9, 10, 11]

    fixed_micro = fluid.FluidDistributedSampler(
        dataset,
        rank=0,
        world_size=2,
        global_batch=3,
        batch_mode="fixed_micro",
    )
    fixed_micro.set_rank_weights({0: 1.0, 1: 0.0})
    fixed_micro.set_epoch(5)
    state = fixed_micro.state_dict()
    restored = fluid.FluidDistributedSampler(dataset, rank=0, world_size=2, global_batch=1)
    restored.load_state_dict(state)

    assert list(restored) == [0, 1, 2, 6, 7, 8]
    assert restored.state_dict()["epoch"] == 5

    ddp_state = fluid.WeightedDDPState(local_rank=1)
    ddp_state.set_rank_weights({0: 1.0, 1: 0.5}, version=4)
    restored_ddp = fluid.WeightedDDPState()
    restored_ddp.load_state_dict(ddp_state.state_dict())

    assert restored_ddp.local_rank == 1
    assert restored_ddp.local_weight == 0.5
    assert restored_ddp.total_weight == 1.5
    assert restored_ddp.version == 4


def test_checkpoint_registry_uses_latest_committed_only() -> None:
    registry = fluid.CheckpointRegistry(
        (
            fluid.CheckpointRecord(
                "old",
                "/checkpoints/old",
                step=1,
                epoch=1,
                status=fluid.CheckpointStatus.COMMITTED,
            ),
            fluid.CheckpointRecord(
                "new-but-staged",
                "/checkpoints/new-but-staged",
                step=9,
                epoch=9,
                status=fluid.CheckpointStatus.STAGED,
            ),
            fluid.CheckpointRecord(
                "new-committed",
                "/checkpoints/new-committed",
                step=8,
                epoch=4,
                status=fluid.CheckpointStatus.COMMITTED,
            ),
            fluid.CheckpointRecord(
                "failed",
                "/checkpoints/failed",
                step=10,
                epoch=10,
                status=fluid.CheckpointStatus.FAILED,
            ),
        )
    )

    latest = registry.latest_committed()

    assert latest is not None
    assert latest.id == "new-committed"
    assert latest.committed


def _mesh_state(
    *,
    world_size: int,
    axes: tuple[fluid.AxisSpec, ...],
    realizations: tuple[fluid.RealizationSpec, ...],
    policy: fluid.RecoveryPolicy,
    checkpoint: fluid.CheckpointRecord | None = None,
) -> fluid.LayoutState:
    base = fluid.simple_dp_state(world_size, policy=policy)
    mesh = fluid.MeshSpec("train", axes=axes, device_ids=tuple(str(i) for i in range(world_size)))
    registry = (
        fluid.CheckpointRegistry((checkpoint,))
        if checkpoint is not None
        else fluid.CheckpointRegistry()
    )
    return replace(
        base,
        organization=fluid.Organization(meshes={"train": mesh}),
        realizations=realizations,
        checkpoints=registry,
    )
