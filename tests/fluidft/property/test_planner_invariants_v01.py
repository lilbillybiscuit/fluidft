from __future__ import annotations

from dataclasses import replace

import pytest

import fluidft as fluid


def _state_with_spare(policy: fluid.RecoveryPolicy) -> fluid.LayoutState:
    state = fluid.simple_dp_state(2, policy=policy)
    return replace(
        state,
        devices={
            **state.devices,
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


def _state_with_checkpoint(policy: fluid.RecoveryPolicy) -> fluid.LayoutState:
    return replace(
        fluid.simple_dp_state(4, policy=policy),
        checkpoints=fluid.CheckpointRegistry(
            (
                fluid.CheckpointRecord(
                    "committed",
                    "/checkpoints/committed",
                    step=5,
                    epoch=1,
                    status=fluid.CheckpointStatus.COMMITTED,
                ),
            )
        ),
    )


@pytest.mark.parametrize(
    ("name", "state", "event", "policy", "features", "expected_action"),
    [
        (
            "rebalance degraded rank",
            fluid.simple_dp_state(3, policy=fluid.RecoveryPolicy(allow=["rebalance"])),
            fluid.ResourceEvent.degrade("1", 0.5),
            fluid.RecoveryPolicy(allow=["rebalance"]),
            set(),
            fluid.RepairKind.REBALANCE_WORK.value,
        ),
        (
            "drop lost dp rank",
            fluid.simple_dp_state(
                4,
                policy=fluid.RecoveryPolicy(
                    allow=["drop_structural_unit"],
                    min_axes={"dp": 2},
                ),
            ),
            fluid.ResourceEvent.loss("2"),
            fluid.RecoveryPolicy(allow=["drop_structural_unit"], min_axes={"dp": 2}),
            {"live_group_rebuild"},
            fluid.RepairKind.DROP_STRUCTURAL_UNIT.value,
        ),
        (
            "hold inadmissible join as spare",
            _state_with_spare(
                fluid.RecoveryPolicy(
                    allow=["join"],
                    admission=fluid.AdmissionPolicy(fluid.AdmissionMode.HOLD_AS_SPARE),
                )
            ),
            fluid.ResourceEvent("join:2", "join", "2"),
            fluid.RecoveryPolicy(
                allow=["join"],
                admission=fluid.AdmissionPolicy(fluid.AdmissionMode.HOLD_AS_SPARE),
            ),
            set(),
            fluid.RepairKind.ADMIT_UNIT.value,
        ),
        (
            "restore committed checkpoint when live drop is not certifiable",
            _state_with_checkpoint(
                fluid.RecoveryPolicy(
                    allow=["drop_structural_unit", "restore_checkpoint"],
                    min_axes={"dp": 4},
                )
            ),
            fluid.ResourceEvent.loss("3"),
            fluid.RecoveryPolicy(
                allow=["drop_structural_unit", "restore_checkpoint"],
                min_axes={"dp": 4},
            ),
            set(),
            fluid.RepairKind.RESTORE_CHECKPOINT.value,
        ),
    ],
)
def test_certified_plans_obey_epoch_transaction_and_policy_invariants(
    name: str,
    state: fluid.LayoutState,
    event: fluid.ResourceEvent,
    policy: fluid.RecoveryPolicy,
    features: set[str],
    expected_action: str,
) -> None:
    decision = fluid.recover(state, event, policy=policy, backend_features=features)

    assert decision.ok, name
    assert decision.plan.action == expected_action
    assert decision.plan.target_state.epoch == state.epoch + 1
    assert _op_kinds(decision.plan)[-1] == fluid.OpKind.COMMIT_EPOCH.value
    assert _certificate_item(decision.plan, "C_TRANSACTIONAL").ok
    assert _certificate_item(decision.plan, "C_EPOCH_FRESH").ok
    assert _certificate_item(decision.plan, "C_POLICY_ALLOWED").ok
    assert _certificate_item(decision.plan, "C_STATE_AVAILABLE").ok
    assert all(device.active_like for device in decision.plan.target_state.active_devices.values())


@pytest.mark.parametrize(
    ("world_size", "lost_rank", "min_dp"),
    [
        (2, "1", 1),
        (3, "0", 2),
        (4, "2", 3),
        (5, "4", 4),
    ],
)
def test_drop_structural_unit_preserves_survivor_mesh_shape(
    world_size: int,
    lost_rank: str,
    min_dp: int,
) -> None:
    policy = fluid.RecoveryPolicy(
        allow=["drop_structural_unit"],
        min_axes={"dp": min_dp},
    )
    state = fluid.simple_dp_state(world_size, policy=policy)

    decision = fluid.recover(
        state,
        fluid.ResourceEvent.loss(lost_rank),
        policy=policy,
        backend_features={"live_group_rebuild"},
    )

    assert decision.ok
    assert decision.plan.action == fluid.RepairKind.DROP_STRUCTURAL_UNIT.value
    assert decision.plan.target_state.mesh.shape == (world_size - 1,)
    assert set(decision.plan.target_state.mesh.device_ids) == {
        str(rank) for rank in range(world_size)
    } - {lost_rank}
    assert decision.plan.metadata["failed"] == (lost_rank,)


@pytest.mark.parametrize(
    ("weights", "global_batch", "expected_counts"),
    [
        ({0: 1.0, 1: 1.0}, 4, {0: 2, 1: 2}),
        ({0: 1.0, 1: 2.0, 2: 0.0}, 6, {0: 2, 1: 4, 2: 0}),
        ({0: 3.0, 1: 1.0}, 5, {0: 4, 1: 1}),
        ({0: 0.0, 1: 1.0, 2: 1.0}, 5, {0: 0, 1: 3, 2: 2}),
    ],
)
def test_fixed_global_sampler_partitions_each_global_batch_deterministically(
    weights: dict[int, float],
    global_batch: int,
    expected_counts: dict[int, int],
) -> None:
    dataset = range(global_batch)
    world_size = len(weights)
    per_rank = {}
    for rank in range(world_size):
        sampler = fluid.FluidDistributedSampler(
            dataset,
            rank=rank,
            world_size=world_size,
            global_batch=global_batch,
            batch_mode="fixed_global",
        )
        sampler.set_rank_weights(weights)
        per_rank[rank] = list(sampler)

    assert {rank: len(items) for rank, items in per_rank.items()} == expected_counts
    combined = [item for rank in range(world_size) for item in per_rank[rank]]
    assert sorted(combined) == list(range(global_batch))
    assert len(combined) == len(set(combined))


def test_checkpoint_fallback_rejects_uncommitted_records_and_fails_closed() -> None:
    policy = fluid.RecoveryPolicy(
        allow=["restore_checkpoint"],
        min_axes={"dp": 4},
    )
    state = replace(
        fluid.simple_dp_state(4, policy=policy),
        checkpoints=fluid.CheckpointRegistry(
            (
                fluid.CheckpointRecord(
                    "requested",
                    "/checkpoints/requested",
                    step=2,
                    status=fluid.CheckpointStatus.REQUESTED,
                ),
                fluid.CheckpointRecord(
                    "staged",
                    "/checkpoints/staged",
                    step=3,
                    status=fluid.CheckpointStatus.STAGED,
                ),
            )
        ),
    )

    decision = fluid.recover(state, fluid.ResourceEvent.loss("1"), policy=policy)

    assert not decision.ok
    assert decision.plan.id == "fail_closed"
    assert state.checkpoints.latest_committed() is None
    assert all(
        candidate.metadata.get("checkpoint_committed") is not True
        for candidate in decision.candidates
    )


def _op_kinds(plan: fluid.RecoveryPlan) -> list[str]:
    return [
        op.kind.value if isinstance(op.kind, fluid.OpKind) else str(op.kind)
        for op in plan.ops
    ]


def _certificate_item(plan: fluid.RecoveryPlan, name: str) -> fluid.CertificateItem:
    for item in plan.certificate.items:
        if item.name == name:
            return item
    raise AssertionError(f"missing certificate item {name}")
