"""Tests for the small declarative event -> transition planning API."""

from __future__ import annotations

import fluidft as flft
import pytest
from fluidft.compute.axes import Replicated, Sharded

from _state_helpers import make_state, small_param


def test_loss_planning_uses_current_logical_axis_position_after_drop():
    devices = [
        flft.Device(
            id=i,
            type="cuda",
            mem=16 * 1024**3,
            flops=8e12,
            node_id=i // 3,
        )
        for i in range(6)
    ]
    state = make_state(
        mesh_shape=(2, 3),
        mesh_dim_names=("dp", "tp"),
        mesh_dim_types=(Replicated(), Sharded()),
        tensors=[small_param("layer.weight", shape=(1536, 1024))],
        placements={("layer.weight", "tp"): flft.Shard(dim=0)},
        devices=devices,
    )

    first = flft.plan_loss_for_device_id(state, 1)
    assert isinstance(first.transition, flft.DropUnit)
    assert first.transition.axis_name == "dp"
    assert first.transition.axis_position == 0

    state = first.new_state
    assert [d.id for d in state.mesh.devices] == [3, 4, 5]

    second = flft.plan_loss_for_device_id(state, 4)
    assert second.affected["tp"] == 1
    assert second.transition.axis_name == "tp"


def test_loss_planning_reports_compressed_position_when_survivor_row_remains():
    devices = [
        flft.Device(
            id=i,
            type="cuda",
            mem=16 * 1024**3,
            flops=8e12,
            node_id=i // 3,
        )
        for i in range(9)
    ]
    state = make_state(
        mesh_shape=(3, 3),
        mesh_dim_names=("dp", "tp"),
        mesh_dim_types=(Replicated(), Sharded()),
        tensors=[small_param("layer.weight", shape=(1536, 1024))],
        placements={("layer.weight", "tp"): flft.Shard(dim=0)},
        devices=devices,
    )

    first = flft.plan_loss_for_device_id(state, 1)
    state = first.new_state

    second = flft.plan_loss_for_device_id(state, 4)
    assert isinstance(second.transition, flft.DropUnit)
    assert second.affected["dp"] == 0
    assert second.transition.axis_position == 0
    assert second.as_record()["new_mesh_shape"] == [1, 3]


def test_device_by_id_rejects_unknown_rank():
    state = make_state(
        mesh_shape=(1, 1),
        mesh_dim_names=("dp", "tp"),
        mesh_dim_types=(Replicated(), Sharded()),
        tensors=[small_param("layer.weight", shape=(1536, 1024))],
        placements={("layer.weight", "tp"): flft.Shard(dim=0)},
        devices=[flft.Device(id=0, type="cuda", mem=16 * 1024**3, flops=8e12, node_id=0)],
    )
    with pytest.raises(KeyError):
        flft.loss_event_for_device_id(state, 999)


def test_plan_loss_roundtrip_record_includes_next_mesh_shape():
    state = make_state(
        mesh_shape=(2, 2),
        mesh_dim_names=("dp", "tp"),
        mesh_dim_types=(Replicated(), Sharded()),
        tensors=[small_param("layer.weight", shape=(1536, 1024))],
        placements={("layer.weight", "tp"): flft.Shard(dim=0)},
        devices=[flft.Device(id=i, type="cuda", mem=16 * 1024**3, flops=8e12, node_id=i // 2) for i in range(4)],
    )
    decision = flft.plan_loss_for_device_id(state, 1)
    rec = decision.as_record()

    assert rec["event"] == "Loss"
    assert rec["transition"] == "DropUnit"
    assert rec["new_mesh_shape"] in ([1, 2], [2, 1])
    assert decision.new_state is not state


def test_plan_losses_applies_decisions_in_order_and_updates_state():
    state = make_state(
        mesh_shape=(3, 1),
        mesh_dim_names=("dp", "tp"),
        mesh_dim_types=(Replicated(), Sharded()),
        tensors=[small_param("layer.weight", shape=(1536, 1024))],
        placements={("layer.weight", "tp"): flft.Shard(dim=0)},
        devices=[flft.Device(id=i, type="cuda", mem=16 * 1024**3, flops=8e12, node_id=0) for i in range(3)],
    )

    final_state, decisions = flft.plan_losses(state, [1, 2])

    assert len(decisions) == 2
    assert all(decision.transition.axis_name == "dp" for decision in decisions)
    assert decisions[0].affected["dp"] in {0, 1}
    assert [d.id for d in final_state.mesh.devices] == [0]
