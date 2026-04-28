"""Unit tests for the Staged AxisType (P4).

Covers:
  - Staged.contiguous_assignment: even and uneven layer/stage splits
  - Staged.shrink_valid: structural check (1 <= k' < k)
  - Staged.shrink_effect: re-partitions the layer assignment
  - Shrink.apply on a Staged axis: drops high positions and re-assigns layers
  - Layout.layer_assignment / set_layer_assignment round-trip
  - Planner integration: PP-only Loss picks Shrink(PP, k-1)
"""

from __future__ import annotations

import pytest

import fluidft as flft
from fluidft.compute.axes import Replicated, Staged

from _state_helpers import make_state, small_param


# ---------------------------------------------------------------------------
# contiguous_assignment
# ---------------------------------------------------------------------------


class TestContiguousAssignment:
    def test_even_split(self):
        """8 layers / 4 stages -> 2 layers per stage."""
        a = Staged.contiguous_assignment(num_layers=8, num_stages=4)
        assert a == [0, 0, 1, 1, 2, 2, 3, 3]

    def test_uneven_split_remainder_to_first_stages(self):
        """10 layers / 4 stages -> stages 0,1 get 3 layers, 2,3 get 2."""
        a = Staged.contiguous_assignment(num_layers=10, num_stages=4)
        assert a == [0, 0, 0, 1, 1, 1, 2, 2, 3, 3]

    def test_single_stage(self):
        a = Staged.contiguous_assignment(num_layers=12, num_stages=1)
        assert a == [0] * 12

    def test_one_layer_per_stage(self):
        a = Staged.contiguous_assignment(num_layers=4, num_stages=4)
        assert a == [0, 1, 2, 3]

    def test_zero_or_negative_raises(self):
        with pytest.raises(ValueError):
            Staged.contiguous_assignment(num_layers=0, num_stages=4)
        with pytest.raises(ValueError):
            Staged.contiguous_assignment(num_layers=4, num_stages=0)


# ---------------------------------------------------------------------------
# Layout.layer_assignment round-trip
# ---------------------------------------------------------------------------


class TestLayoutLayerAssignment:
    def test_set_then_get_returns_copy(self):
        st = make_state(
            mesh_shape=(4,),
            mesh_dim_names=("pp",),
            mesh_dim_types=(Staged(num_layers=8),),
            tensors=[small_param("layer.0.weight", shape=(16, 16))],
        )
        st.layout.set_layer_assignment("pp", [0, 0, 1, 1, 2, 2, 3, 3])
        got = st.layout.layer_assignment("pp")
        assert got == [0, 0, 1, 1, 2, 2, 3, 3]
        # Ensure we got a copy, not the internal list
        got.append(99)
        assert st.layout.layer_assignment("pp") == [0, 0, 1, 1, 2, 2, 3, 3]

    def test_unknown_axis_returns_empty(self):
        st = make_state(
            mesh_shape=(4,),
            mesh_dim_names=("pp",),
            mesh_dim_types=(Staged(num_layers=8),),
            tensors=[small_param("w", shape=(16, 16))],
        )
        assert st.layout.layer_assignment("nonexistent") == []


# ---------------------------------------------------------------------------
# Staged validity
# ---------------------------------------------------------------------------


class TestStagedValidity:
    def test_shrink_valid_structural(self):
        s = Staged(num_layers=8)
        assert s.shrink_valid(k=4, k_prime=3, tensors=[], layout=None, axis_name="pp")
        assert s.shrink_valid(k=4, k_prime=2, tensors=[], layout=None, axis_name="pp")
        assert s.shrink_valid(k=4, k_prime=1, tensors=[], layout=None, axis_name="pp")
        # k' >= k or k' < 1 invalid
        assert not s.shrink_valid(k=4, k_prime=4, tensors=[], layout=None, axis_name="pp")
        assert not s.shrink_valid(k=4, k_prime=0, tensors=[], layout=None, axis_name="pp")
        assert not s.shrink_valid(k=4, k_prime=-1, tensors=[], layout=None, axis_name="pp")

    def test_grow_valid_requires_correct_device_count(self):
        s = Staged(num_layers=8)
        st = make_state(
            mesh_shape=(2, 4),
            mesh_dim_names=("dp", "pp"),
            mesh_dim_types=(Replicated(), Staged(num_layers=8)),
            tensors=[small_param("w", shape=(16, 16))],
        )
        # Adding 1 to PP needs unit_size("pp") = 2 new devices.
        new_d = [
            flft.Device(id=10, type="cuda", mem=16 * 1024**3, flops=8e12, node_id=0),
            flft.Device(id=11, type="cuda", mem=16 * 1024**3, flops=8e12, node_id=0),
        ]
        assert s.grow_valid(
            k=4, k_prime=5, new_devices=new_d,
            tensors=st.tensors, layout=st.layout, axis_name="pp",
        )
        # Wrong device count.
        assert not s.grow_valid(
            k=4, k_prime=5, new_devices=new_d[:1],
            tensors=st.tensors, layout=st.layout, axis_name="pp",
        )


# ---------------------------------------------------------------------------
# Staged.shrink_effect
# ---------------------------------------------------------------------------


class TestStagedShrinkEffect:
    def test_shrink_repartitions_layer_assignment(self):
        st = make_state(
            mesh_shape=(4,),
            mesh_dim_names=("pp",),
            mesh_dim_types=(Staged(num_layers=8),),
            tensors=[small_param("w", shape=(16, 16))],
        )
        st.layout.set_layer_assignment("pp", Staged.contiguous_assignment(8, 4))
        s = Staged(num_layers=8)
        new_layout = s.shrink_effect(st.layout, "pp", k_prime=2)
        assert new_layout.layer_assignment("pp") == [0, 0, 0, 0, 1, 1, 1, 1]

    def test_shrink_uses_num_layers_when_no_prior(self):
        st = make_state(
            mesh_shape=(4,),
            mesh_dim_names=("pp",),
            mesh_dim_types=(Staged(num_layers=10),),
            tensors=[small_param("w", shape=(16, 16))],
        )
        # No prior layer_assignment set.
        s = Staged(num_layers=10)
        new_layout = s.shrink_effect(st.layout, "pp", k_prime=2)
        assert new_layout.layer_assignment("pp") == [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]


# ---------------------------------------------------------------------------
# Shrink.apply on Staged axis
# ---------------------------------------------------------------------------


class TestStagedShrinkApply:
    def test_shrink_pp_4_to_2_succeeds(self):
        st = make_state(
            mesh_shape=(4,),
            mesh_dim_names=("pp",),
            mesh_dim_types=(Staged(num_layers=8),),
            tensors=[small_param("w", shape=(16, 16))],
        )
        st.layout.set_layer_assignment("pp", Staged.contiguous_assignment(8, 4))
        t = flft.Shrink(axis_name="pp", new_size=2)
        result = t.apply(st)
        new = result.new_state
        assert new.mesh.axis("pp").size == 2
        assert len(new.mesh.devices) == 2
        # Layer assignment was re-partitioned for 2 stages.
        assert new.layout.layer_assignment("pp") == [0, 0, 0, 0, 1, 1, 1, 1]
        assert flft.validate(new).ok

    def test_shrink_pp_drops_high_positions(self):
        """Surviving devices should be the ones at the lowest PP positions."""
        st = make_state(
            mesh_shape=(4,),
            mesh_dim_names=("pp",),
            mesh_dim_types=(Staged(num_layers=8),),
            tensors=[small_param("w", shape=(16, 16))],
        )
        st.layout.set_layer_assignment("pp", Staged.contiguous_assignment(8, 4))
        original_low_ids = {d.id for d in st.mesh.devices[:2]}
        t = flft.Shrink(axis_name="pp", new_size=2)
        result = t.apply(st)
        survivor_ids = {d.id for d in result.new_state.mesh.devices}
        assert survivor_ids == original_low_ids


# ---------------------------------------------------------------------------
# Planner integration: PP-only Loss
# ---------------------------------------------------------------------------


class TestPlannerOnStaged:
    def test_pp_loss_picks_shrink_or_falls_back(self):
        """Lose one PP rank in a PP=4 mesh. The planner enumerates Shrink(pp, 3)
        which is structurally valid (and post-state is valid) -- it should
        pick that or fall back to CkptFallback if cost ranks them otherwise.
        """
        st = make_state(
            mesh_shape=(4,),
            mesh_dim_names=("pp",),
            mesh_dim_types=(Staged(num_layers=12),),
            tensors=[small_param("w", shape=(16, 16))],
        )
        st.layout.set_layer_assignment("pp", Staged.contiguous_assignment(12, 4))
        st.layer_mem_bytes = 1024 * 1024  # 1 MiB per layer; well within device.mem
        planner = flft.Planner(policy=flft.Policy.default())
        failed = st.mesh.devices[2]
        plan = planner.plan(st, flft.Loss(device=failed))
        # Could be Shrink(pp, 3) or CkptFallback depending on cost ordering;
        # either way the chosen plan must produce a valid post-state.
        assert isinstance(
            plan,
            (flft.RepartitionStage, flft.Shrink, flft.CheckpointFallback, flft.DropUnit),
        )
        if not isinstance(plan, flft.CheckpointFallback):
            res = plan.apply(st)
            assert flft.validate(res.new_state).ok
