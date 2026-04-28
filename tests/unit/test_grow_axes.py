"""Unit tests for Grow on Sharded and Staged axes.

Replicated Grow has been covered since P2; these tests pin down the new
behavior added by the bridge-PG patch:

  - Sharded: Grow re-shards each tensor across the new (k_prime > k) ranks.
    The per-rank shard size shrinks (shape[dim] / k_prime); validity
    requires shape[dim] % k_prime == 0.
  - Staged: Grow re-partitions layers across the new (k_prime > k) stages.
    layer_assignment is recomputed via Staged.contiguous_assignment.
"""
from __future__ import annotations

import pytest

import fluidft as flft
from fluidft.compute.axes import Replicated, Sharded, Staged
from fluidft.observe.events import Join

from _state_helpers import make_state, small_param


def _device(i: int, node_id: int = 0):
    return flft.Device(
        id=i, type="cuda", mem=80 * 1024**3, flops=8e12, node_id=node_id,
    )


# ---------------------------------------------------------------------------
# Sharded Grow
# ---------------------------------------------------------------------------


class TestGrowSharded:
    def test_grow_sharded_validity_requires_divisibility(self):
        state = make_state(
            mesh_shape=(2,), mesh_dim_names=("tp",),
            mesh_dim_types=(Sharded(),),
            tensors=[small_param("w", (12, 16))],
            placements={("w", "tp"): flft.Shard(dim=0)},
        )
        new_devs = [_device(2), _device(3)]
        # 12 / 4 = 3 is integral -> valid.
        ok = flft.Grow(axis_name="tp", new_size=4, new_devices=new_devs)
        assert ok.is_valid(state)

        # Add a tensor whose shape isn't divisible by 4.
        bad = make_state(
            mesh_shape=(2,), mesh_dim_names=("tp",),
            mesh_dim_types=(Sharded(),),
            tensors=[small_param("w", (10, 16))],  # 10 % 4 != 0
            placements={("w", "tp"): flft.Shard(dim=0)},
        )
        bad_grow = flft.Grow(axis_name="tp", new_size=4, new_devices=new_devs)
        assert not bad_grow.is_valid(bad)

    def test_grow_sharded_apply_changes_mesh_shape(self):
        state = make_state(
            mesh_shape=(2,), mesh_dim_names=("tp",),
            mesh_dim_types=(Sharded(),),
            tensors=[small_param("w", (12, 16))],
            placements={("w", "tp"): flft.Shard(dim=0)},
        )
        grow = flft.Grow(
            axis_name="tp", new_size=4, new_devices=[_device(2), _device(3)],
        )
        result = grow.apply(state)
        assert result.new_state.mesh.axis("tp").size == 4
        # Still C1..C5 valid.
        v = flft.validate(result.new_state)
        assert v.ok, v.reason()

    def test_grow_sharded_preserves_tensor_metadata(self):
        state = make_state(
            mesh_shape=(2,), mesh_dim_names=("tp",),
            mesh_dim_types=(Sharded(),),
            tensors=[small_param("w", (12, 16))],
            placements={("w", "tp"): flft.Shard(dim=0)},
        )
        grow = flft.Grow(
            axis_name="tp", new_size=4, new_devices=[_device(2), _device(3)],
        )
        result = grow.apply(state)
        assert result.new_state.tensors == state.tensors
        # Placement is still Shard on dim 0.
        p = result.new_state.layout.placement("w", "tp")
        assert isinstance(p, flft.Shard)
        assert p.dim == 0

    def test_grow_emits_redistribute_in_plan(self):
        state = make_state(
            mesh_shape=(2,), mesh_dim_names=("tp",),
            mesh_dim_types=(Sharded(),),
            tensors=[small_param("w", (12, 16))],
            placements={("w", "tp"): flft.Shard(dim=0)},
        )
        grow = flft.Grow(
            axis_name="tp", new_size=4, new_devices=[_device(2), _device(3)],
        )
        plan = grow.plan(state)
        assert any("Redistribute" in op for op in plan), plan
        assert any("MigrateOpt" in op for op in plan), plan
        assert any("RebuildGroups" in op for op in plan), plan


# ---------------------------------------------------------------------------
# Staged Grow
# ---------------------------------------------------------------------------


class TestGrowStaged:
    def test_grow_staged_validity(self):
        state = make_state(
            mesh_shape=(2,), mesh_dim_names=("pp",),
            mesh_dim_types=(Staged(num_layers=8),),
            tensors=[small_param("w", (16, 16))],
        )
        ok = flft.Grow(
            axis_name="pp", new_size=4, new_devices=[_device(2), _device(3)],
        )
        assert ok.is_valid(state)

    def test_grow_staged_repartitions_layers(self):
        state = make_state(
            mesh_shape=(2,), mesh_dim_names=("pp",),
            mesh_dim_types=(Staged(num_layers=8),),
            tensors=[small_param("w", (16, 16))],
        )
        # Pre-seed a 2-stage assignment so the Grow has something to expand.
        state.layout.set_layer_assignment(
            "pp", Staged.contiguous_assignment(8, 2),
        )
        assert state.layout.layer_assignment("pp") == [0, 0, 0, 0, 1, 1, 1, 1]

        grow = flft.Grow(
            axis_name="pp", new_size=4, new_devices=[_device(2), _device(3)],
        )
        result = grow.apply(state)
        new_assn = result.new_state.layout.layer_assignment("pp")
        # 8 layers / 4 stages = 2 each, contiguous.
        assert new_assn == [0, 0, 1, 1, 2, 2, 3, 3]
        assert result.new_state.mesh.axis("pp").size == 4

    def test_grow_staged_validity_post(self):
        state = make_state(
            mesh_shape=(2,), mesh_dim_names=("pp",),
            mesh_dim_types=(Staged(num_layers=8),),
            tensors=[small_param("w", (16, 16))],
        )
        state.layout.set_layer_assignment(
            "pp", Staged.contiguous_assignment(8, 2),
        )
        grow = flft.Grow(
            axis_name="pp", new_size=4, new_devices=[_device(2), _device(3)],
        )
        result = grow.apply(state)
        v = flft.validate(result.new_state)
        assert v.ok, v.reason()


# ---------------------------------------------------------------------------
# Planner: Join event on a multi-axis mesh
# ---------------------------------------------------------------------------


class TestPlannerJoinDispatches:
    def test_join_picks_grow_on_dp(self):
        state = make_state(
            mesh_shape=(4,), mesh_dim_names=("dp",),
            mesh_dim_types=(Replicated(),),
            tensors=[small_param("w", (16, 16))],
        )
        new_dev = _device(99, node_id=99)
        plan = flft.Planner(policy=flft.Policy.default()).plan(
            state, Join(device=new_dev),
        )
        assert isinstance(plan, flft.Grow)
        assert plan.axis_name == "dp"
        assert plan.new_size == 5
        result = plan.apply(state)
        assert flft.validate(result.new_state).ok

    def test_planner_emits_grow_on_pp(self):
        state = make_state(
            mesh_shape=(2,), mesh_dim_names=("pp",),
            mesh_dim_types=(Staged(num_layers=8),),
            tensors=[small_param("w", (16, 16))],
        )
        state.layout.set_layer_assignment(
            "pp", Staged.contiguous_assignment(8, 2),
        )
        new_dev = _device(99)
        plan = flft.Planner(policy=flft.Policy.default()).plan(
            state, Join(device=new_dev),
        )
        assert isinstance(plan, flft.Grow)
        assert plan.axis_name == "pp"
        assert plan.new_size == 3
        result = plan.apply(state)
        assert flft.validate(result.new_state).ok
        # 8 layers / 3 stages = 3+3+2 contiguous.
        assn = result.new_state.layout.layer_assignment("pp")
        assert assn == [0, 0, 0, 1, 1, 1, 2, 2], assn
