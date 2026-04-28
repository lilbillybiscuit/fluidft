"""Unit tests for the seven transitions on a Replicated axis (P2).

These tests cover:
  - is_valid: structural feasibility per axis-type rules
  - plan: the migration-op trace string list (sanity check, used by cost model)
  - apply: post-transition TrainingState passes C1..C5

No torch / no GPU; pure-Python state machine only. The runtime application
of the plan ops is covered by integration tests in tests/integration/.
"""

from __future__ import annotations

import pytest

import fluidft as flft
from fluidft.compute.axes import Replicated, Sharded

from _state_helpers import make_state, small_param


# ----------------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------------


@pytest.fixture
def dp4_state():
    """DP=4 mesh, one parameter, fully replicated. The canonical P2 setup."""
    return make_state(
        mesh_shape=(4,),
        mesh_dim_names=("dp",),
        mesh_dim_types=(Replicated(),),
        tensors=[small_param("layer.weight", shape=(2048, 2048))],
    )


@pytest.fixture
def dp2_tp2_state():
    """DP=2 x TP=2 (one Replicated axis, one Sharded axis). Only DP transitions
    in P2; TP transitions land in P3.
    """
    return make_state(
        mesh_shape=(2, 2),
        mesh_dim_names=("dp", "tp"),
        mesh_dim_types=(Replicated(), Sharded()),
        tensors=[small_param("layer.weight", shape=(2048, 2048))],
        placements={("layer.weight", "tp"): flft.Shard(dim=0)},
    )


# ----------------------------------------------------------------------------
# DropUnit
# ----------------------------------------------------------------------------


class TestDropUnit:
    def test_valid_on_replicated(self, dp4_state):
        t = flft.DropUnit(axis_name="dp", axis_position=2)
        assert t.is_valid(dp4_state)

    def test_invalid_on_sharded(self, dp2_tp2_state):
        t = flft.DropUnit(axis_name="tp", axis_position=0)
        assert not t.is_valid(dp2_tp2_state)

    def test_invalid_on_size_one_axis(self):
        st = make_state(
            mesh_shape=(1,),
            mesh_dim_names=("dp",),
            mesh_dim_types=(Replicated(),),
            tensors=[small_param()],
        )
        t = flft.DropUnit(axis_name="dp", axis_position=0)
        assert not t.is_valid(st)

    def test_invalid_position_out_of_range(self, dp4_state):
        t = flft.DropUnit(axis_name="dp", axis_position=10)
        assert not t.is_valid(dp4_state)

    def test_apply_shrinks_axis_by_one(self, dp4_state):
        t = flft.DropUnit(axis_name="dp", axis_position=1)
        result = t.apply(dp4_state)
        assert result.new_state.mesh.axis("dp").size == 3
        assert len(result.new_state.mesh.devices) == 3

    def test_apply_drops_correct_device_id(self, dp4_state):
        # DP=4 means devices 0..3 each in its own dp-position.
        t = flft.DropUnit(axis_name="dp", axis_position=1)
        result = t.apply(dp4_state)
        ids = sorted(d.id for d in result.new_state.mesh.devices)
        assert ids == [0, 2, 3]

    def test_apply_preserves_layout(self, dp4_state):
        t = flft.DropUnit(axis_name="dp", axis_position=0)
        result = t.apply(dp4_state)
        # All placements are still Replicate (Replicated axis -> C5 satisfied).
        for tensor in result.new_state.tensors:
            for axis in result.new_state.mesh.axes:
                p = result.new_state.layout.placement(tensor.fqn, axis.name)
                assert isinstance(p, flft.Replicate)

    def test_apply_passes_validity(self, dp4_state):
        t = flft.DropUnit(axis_name="dp", axis_position=0)
        result = t.apply(dp4_state)
        assert flft.validate(result.new_state).ok

    def test_plan_uses_split_path(self, dp4_state):
        t = flft.DropUnit(axis_name="dp", axis_position=2)
        plan = t.plan(dp4_state)
        assert plan[0] == "Quiesce"
        assert "split" in plan[-1]
        assert "RebuildGroups" in plan[-1]


# ----------------------------------------------------------------------------
# Shrink (Replicated -> sequence of DropUnits)
# ----------------------------------------------------------------------------


class TestShrinkReplicated:
    def test_apply_shrinks_to_target_size(self, dp4_state):
        t = flft.Shrink(axis_name="dp", new_size=2)
        result = t.apply(dp4_state)
        assert result.new_state.mesh.axis("dp").size == 2
        assert flft.validate(result.new_state).ok

    def test_apply_drops_from_top(self, dp4_state):
        t = flft.Shrink(axis_name="dp", new_size=1)
        result = t.apply(dp4_state)
        ids = sorted(d.id for d in result.new_state.mesh.devices)
        assert ids == [0]


# ----------------------------------------------------------------------------
# Grow
# ----------------------------------------------------------------------------


class TestGrow:
    def test_valid_with_correct_device_count(self, dp4_state):
        new_d = [
            flft.Device(id=4, type="cuda", mem=16 * 1024**3, flops=8e12, node_id=0)
        ]
        t = flft.Grow(axis_name="dp", new_size=5, new_devices=new_d)
        assert t.is_valid(dp4_state)

    def test_invalid_without_devices(self, dp4_state):
        t = flft.Grow(axis_name="dp", new_size=5, new_devices=[])
        assert not t.is_valid(dp4_state)

    def test_apply_extends_mesh(self, dp4_state):
        new_d = [
            flft.Device(id=42, type="cuda", mem=16 * 1024**3, flops=8e12, node_id=1)
        ]
        t = flft.Grow(axis_name="dp", new_size=5, new_devices=new_d)
        result = t.apply(dp4_state)
        assert result.new_state.mesh.axis("dp").size == 5
        assert len(result.new_state.mesh.devices) == 5
        assert any(d.id == 42 for d in result.new_state.mesh.devices)

    def test_apply_passes_validity(self, dp4_state):
        new_d = [
            flft.Device(id=99, type="cuda", mem=16 * 1024**3, flops=8e12, node_id=0)
        ]
        t = flft.Grow(axis_name="dp", new_size=5, new_devices=new_d)
        result = t.apply(dp4_state)
        assert flft.validate(result.new_state).ok


# ----------------------------------------------------------------------------
# Rebalance
# ----------------------------------------------------------------------------


class TestRebalance:
    def test_invalid_with_empty_omega(self, dp4_state):
        t = flft.Rebalance(new_omega={})
        assert not t.is_valid(dp4_state)

    def test_invalid_with_negative_omega(self, dp4_state):
        t = flft.Rebalance(new_omega={0: -0.1})
        assert not t.is_valid(dp4_state)

    def test_invalid_with_all_zero_omega(self, dp4_state):
        t = flft.Rebalance(new_omega={0: 0.0, 1: 0.0})
        assert not t.is_valid(dp4_state)

    def test_apply_updates_omega(self, dp4_state):
        t = flft.Rebalance(new_omega={1: 0.5, 2: 0.7})
        result = t.apply(dp4_state)
        assert result.new_state.layout.work_weight(1) == 0.5
        assert result.new_state.layout.work_weight(2) == 0.7
        assert result.new_state.layout.work_weight(0) == 1.0  # default

    def test_apply_preserves_mesh_and_placements(self, dp4_state):
        t = flft.Rebalance(new_omega={0: 0.3})
        result = t.apply(dp4_state)
        assert result.new_state.mesh is dp4_state.mesh
        assert flft.validate(result.new_state).ok


# ----------------------------------------------------------------------------
# Bypass (single-shot)
# ----------------------------------------------------------------------------


class TestBypass:
    def test_valid_when_device_on_replicated_axis(self, dp4_state):
        d = dp4_state.mesh.devices[0]
        t = flft.Bypass(device=d)
        assert t.is_valid(dp4_state)

    def test_invalid_when_only_sharded_axes(self):
        st = make_state(
            mesh_shape=(4,),
            mesh_dim_names=("tp",),
            mesh_dim_types=(Sharded(),),
            tensors=[small_param("w", shape=(2048, 2048))],
            placements={("w", "tp"): flft.Shard(dim=0)},
        )
        t = flft.Bypass(device=st.mesh.devices[0])
        assert not t.is_valid(st)

    def test_apply_returns_same_state(self, dp4_state):
        d = dp4_state.mesh.devices[0]
        t = flft.Bypass(device=d)
        result = t.apply(dp4_state)
        # Single-shot: structural state unchanged. Plan encodes the runtime hook.
        assert result.new_state is dp4_state
        assert "one_shot=True" in result.plan[0]


# ----------------------------------------------------------------------------
# Swap
# ----------------------------------------------------------------------------


class TestSwap:
    def _spare(self, id_=99, mem=16 * 1024**3):
        return flft.Device(
            id=id_, type="cuda", mem=mem, flops=8e12, node_id=0,
            state=flft.DeviceState.SPARE,
        )

    def test_valid_with_real_spare(self, dp4_state):
        failed = dp4_state.mesh.devices[2]
        spare = self._spare()
        t = flft.Swap(failed=failed, spare=spare)
        assert t.is_valid(dp4_state)

    def test_invalid_when_spare_too_small(self, dp4_state):
        failed = dp4_state.mesh.devices[2]
        small_spare = self._spare(mem=1)  # 1 byte; not enough
        t = flft.Swap(failed=failed, spare=small_spare)
        assert not t.is_valid(dp4_state)

    def test_invalid_when_spare_not_spare(self, dp4_state):
        failed = dp4_state.mesh.devices[2]
        not_a_spare = flft.Device(
            id=88, type="cuda", mem=16 * 1024**3, flops=8e12, node_id=0,
            state=flft.DeviceState.ACTIVE,
        )
        t = flft.Swap(failed=failed, spare=not_a_spare)
        assert not t.is_valid(dp4_state)

    def test_apply_substitutes_device_in_mesh(self, dp4_state):
        failed = dp4_state.mesh.devices[1]
        spare = self._spare(id_=200)
        t = flft.Swap(failed=failed, spare=spare)
        result = t.apply(dp4_state)
        ids = [d.id for d in result.new_state.mesh.devices]
        assert failed.id not in ids
        assert 200 in ids
        assert len(result.new_state.mesh.devices) == 4

    def test_apply_marks_spare_active(self, dp4_state):
        failed = dp4_state.mesh.devices[1]
        spare = self._spare(id_=200)
        t = flft.Swap(failed=failed, spare=spare)
        result = t.apply(dp4_state)
        new_d = next(d for d in result.new_state.mesh.devices if d.id == 200)
        assert new_d.state is flft.DeviceState.ACTIVE

    def test_apply_passes_validity(self, dp4_state):
        failed = dp4_state.mesh.devices[1]
        spare = self._spare(id_=200)
        t = flft.Swap(failed=failed, spare=spare)
        result = t.apply(dp4_state)
        assert flft.validate(result.new_state).ok


# ----------------------------------------------------------------------------
# CheckpointFallback
# ----------------------------------------------------------------------------


class TestCheckpointFallback:
    def test_always_valid(self, dp4_state):
        t = flft.CheckpointFallback()
        assert t.is_valid(dp4_state)

    def test_apply_filters_failed_devices(self, dp4_state):
        # Mark device 2 as failed in the global device list.
        from dataclasses import replace as _dc_replace

        broken_state = dp4_state
        broken_state.devices = [
            _dc_replace(d, state=flft.DeviceState.FAILED) if d.id == 2 else d
            for d in broken_state.devices
        ]
        t = flft.CheckpointFallback()
        result = t.apply(broken_state)
        ids = sorted(d.id for d in result.new_state.devices)
        assert 2 not in ids
        assert ids == [0, 1, 3]

    def test_plan_includes_save_and_load(self, dp4_state):
        t = flft.CheckpointFallback(checkpoint_path="/tmp/x")
        plan = t.plan(dp4_state)
        assert any("SaveCheckpoint" in op for op in plan)
        assert any("LoadCheckpoint" in op for op in plan)
        assert any("RebuildWorld" in op for op in plan)
