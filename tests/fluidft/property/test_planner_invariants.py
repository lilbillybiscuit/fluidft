from __future__ import annotations

from dataclasses import replace

import pytest

import fluidft as fluid


@pytest.mark.parametrize(
    ("world_size", "events"),
    [
        (2, (fluid.ResourceEvent.degrade("1", 0.5),)),
        (4, (fluid.ResourceEvent.loss("3"),)),
        (4, (fluid.ResourceEvent.loss("2"), fluid.ResourceEvent.loss("3"))),
        (3, (fluid.ResourceEvent("join:3", fluid.EventKind.JOIN, "3"),)),
    ],
)
def test_certified_plans_keep_handoff_layout_invariants(world_size, events):
    policy = fluid.RecoveryPolicy(
        allow=[
            fluid.Allow.RebalanceWork,
            fluid.Allow.BypassUnit,
            fluid.Allow.DropStructuralUnit,
            fluid.Allow.AdmitUnit,
            fluid.Allow.RestoreCheckpoint,
        ],
        admission=fluid.BundleAdmission(unit="replica", bundle_size=2),
    )
    state = fluid.simple_dp_state(world_size, policy=policy)
    state = replace(
        state,
        checkpoints=fluid.CheckpointRegistry(
            (
                fluid.CheckpointRecord(
                    "ckpt",
                    "/tmp/ckpt",
                    step=1,
                    status=fluid.CheckpointStatus.COMMITTED,
                ),
            )
        ),
    )

    decision = fluid.recover(state, events, backend_features={"live_group_rebuild"})

    assert decision.ok
    target = decision.plan.target_state
    failed_subjects = {
        subject
        for event in events
        if str(event.kind) in {"loss", fluid.EventKind.LOSS.value}
        for subject in event.subjects
    }
    assert not failed_subjects.intersection(target.active_devices)
    assert all(device.active_like for device in target.active_devices.values())
    assert target.epoch == state.epoch + 1
    assert decision.plan.certificate.ok
    assert all(target.sources.for_region(region_id) for region_id, region in target.regions.items() if region.critical)


@pytest.mark.parametrize("tp_size", [2, 4, 8])
def test_planning_only_reshard_targets_valid_axis_sizes(tp_size):
    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.Reshard])
    mesh = fluid.MeshSpec("train").axes(dp=fluid.Axis(1), tp=fluid.Axis(tp_size, min_size=1, valid_sizes="auto"))
    state = fluid.simple_dp_state(tp_size, policy=policy)
    checkpoint_source = fluid.RecoverySource(
        kind="durable_checkpoint",
        ref=fluid.StorageRef(kind="remote_checkpoint", location="/tmp/ckpt", checkpoint_id="ckpt"),
        committed=True,
    )
    state = replace(
        state,
        organization=fluid.Organization(meshes={"train": mesh}),
        realizations=(fluid.RealizationSpec("tp0", "tensor_parallel", ("tp",)),),
        sources=fluid.SourceTable(
            {
                region_id: [checkpoint_source, *state.sources.for_region(region_id)]
                for region_id in state.regions
            }
        ),
    )

    decision = fluid.recover(state, fluid.ResourceEvent.loss(str(tp_size - 1)))

    assert decision.ok
    assert decision.plan.action == "reshard"
    assert decision.plan.metadata["target_size"] in mesh.axis("tp").candidates_below()
    assert decision.plan.target_state.epoch == state.epoch + 1
