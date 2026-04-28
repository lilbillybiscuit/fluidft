"""Unit tests for the Sharded AxisType (P3).

Covers:
  - Sharded.shrink_valid: divisibility checks (Definition 4.2)
  - Sharded.grow_valid: device count + divisibility
  - Shrink.apply on a Sharded axis: post-state passes C1..C5
  - Planner: TP-axis Loss prefers Shrink (Sharded path) over CkptFallback
"""

from __future__ import annotations

import pytest

import fluidft as flft
from fluidft.compute.axes import Replicated, Sharded

from _state_helpers import make_state, small_param


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def dp2_tp4_state():
    """DP=2 x TP=4. The parameter is sharded along TP (Shard(dim=0))."""
    return make_state(
        mesh_shape=(2, 4),
        mesh_dim_names=("dp", "tp"),
        mesh_dim_types=(Replicated(), Sharded()),
        tensors=[small_param("layer.weight", shape=(2048, 1024))],
        placements={("layer.weight", "tp"): flft.Shard(dim=0)},
    )


@pytest.fixture
def dp1_tp4_state():
    """TP-only, shape carefully chosen so 4|2048 and 2|2048 but 3|2048 is False."""
    return make_state(
        mesh_shape=(1, 4),
        mesh_dim_names=("dp", "tp"),
        mesh_dim_types=(Replicated(), Sharded()),
        tensors=[small_param("layer.weight", shape=(2048, 1024))],
        placements={("layer.weight", "tp"): flft.Shard(dim=0)},
    )


# ---------------------------------------------------------------------------
# Sharded axis-type operations
# ---------------------------------------------------------------------------


class TestShardedValidity:
    def test_shrink_valid_with_divisible_new_size(self, dp2_tp4_state):
        """2048 % 2 == 0 -> Shrink(tp, 2) is valid."""
        sharded = dp2_tp4_state.mesh.axis("tp").type
        assert sharded.shrink_valid(
            k=4, k_prime=2,
            tensors=dp2_tp4_state.tensors, layout=dp2_tp4_state.layout,
            axis_name="tp",
        )

    def test_shrink_invalid_when_new_size_does_not_divide(self, dp2_tp4_state):
        """2048 % 3 != 0 -> Shrink(tp, 3) is invalid for a (2048, 1024) param."""
        sharded = dp2_tp4_state.mesh.axis("tp").type
        # Make a tensor whose sharded dim is NOT divisible by 3.
        st = make_state(
            mesh_shape=(1, 4),
            mesh_dim_names=("dp", "tp"),
            mesh_dim_types=(Replicated(), Sharded()),
            tensors=[small_param("w", shape=(2048, 1024))],
            placements={("w", "tp"): flft.Shard(dim=0)},
        )
        assert not sharded.shrink_valid(
            k=4, k_prime=3,
            tensors=st.tensors, layout=st.layout, axis_name="tp",
        )

    def test_shrink_invalid_when_target_geq_k(self, dp2_tp4_state):
        sharded = dp2_tp4_state.mesh.axis("tp").type
        assert not sharded.shrink_valid(
            k=4, k_prime=4,
            tensors=dp2_tp4_state.tensors, layout=dp2_tp4_state.layout,
            axis_name="tp",
        )

    def test_grow_valid_requires_correct_device_count(self, dp2_tp4_state):
        """Adding TP=5 from TP=4 needs (5-4)*unit_size('tp')=2 new devices
        (one per DP row)."""
        sharded = dp2_tp4_state.mesh.axis("tp").type
        new_d = [
            flft.Device(id=10, type="cuda", mem=16 * 1024**3, flops=8e12, node_id=0),
            flft.Device(id=11, type="cuda", mem=16 * 1024**3, flops=8e12, node_id=0),
        ]
        # Note: 2048 % 5 != 0 so this will be rejected by divisibility even
        # though the device count is correct -- this matches grammar §4.2.
        assert not sharded.grow_valid(
            k=4, k_prime=5, new_devices=new_d,
            tensors=dp2_tp4_state.tensors, layout=dp2_tp4_state.layout,
            axis_name="tp",
        )

    def test_grow_valid_with_divisible_target(self, dp2_tp4_state):
        """TP 4 -> 8: (8-4)*2 = 8 devices needed; 2048 % 8 == 0."""
        sharded = dp2_tp4_state.mesh.axis("tp").type
        new_d = [
            flft.Device(id=20 + i, type="cuda", mem=16 * 1024**3,
                        flops=8e12, node_id=0)
            for i in range(8)
        ]
        assert sharded.grow_valid(
            k=4, k_prime=8, new_devices=new_d,
            tensors=dp2_tp4_state.tensors, layout=dp2_tp4_state.layout,
            axis_name="tp",
        )


# ---------------------------------------------------------------------------
# valid_sizes_for_transformer (grammar §5.1 spec table)
# ---------------------------------------------------------------------------


class TestValidSizesForTransformer:
    def test_llama_7b(self):
        """Llama-7B: H=4096, H_f=11008, n_h=32 -> {1, 2, 4, 8, 16, 32}."""
        sizes = Sharded.valid_sizes_for_transformer(H=4096, H_f=11008, n_h=32)
        assert sizes == [1, 2, 4, 8, 16, 32]

    def test_llama_70b(self):
        """Llama-70B: H=8192, H_f=28672, n_h=64 -> {1, 2, 4, 8, 16, 32, 64}."""
        sizes = Sharded.valid_sizes_for_transformer(H=8192, H_f=28672, n_h=64)
        assert sizes == [1, 2, 4, 8, 16, 32, 64]

    def test_sample_model(self):
        """sample-model: H=2048, H_f=5504, n_h=16 -> {1, 2, 4, 8, 16}."""
        sizes = Sharded.valid_sizes_for_transformer(H=2048, H_f=5504, n_h=16)
        assert sizes == [1, 2, 4, 8, 16]


# ---------------------------------------------------------------------------
# Shrink.apply on Sharded axis
# ---------------------------------------------------------------------------


class TestShardedShrinkApply:
    def test_shrink_tp_4_to_2_succeeds(self, dp2_tp4_state):
        t = flft.Shrink(axis_name="tp", new_size=2)
        result = t.apply(dp2_tp4_state)
        assert result.new_state.mesh.axis("tp").size == 2
        assert result.new_state.mesh.axis("dp").size == 2  # unchanged
        # 2 (DP) * 2 (TP) = 4 surviving devices
        assert len(result.new_state.mesh.devices) == 4
        # Post-state is C1..C5 valid: 2048 / 2 = 1024 per shard.
        assert flft.validate(result.new_state).ok

    def test_shrink_tp_to_invalid_size_raises(self, dp2_tp4_state):
        t = flft.Shrink(axis_name="tp", new_size=3)
        with pytest.raises(ValueError, match="divisibility"):
            t.apply(dp2_tp4_state)

    def test_plan_includes_redistribute_and_migrateopt(self, dp2_tp4_state):
        t = flft.Shrink(axis_name="tp", new_size=2)
        plan = t.plan(dp2_tp4_state)
        # For each parameter we should see one Redistribute and one MigrateOpt.
        n_params = sum(1 for tens in dp2_tp4_state.tensors if tens.role == "parameter")
        assert sum(1 for op in plan if op.startswith("Redistribute")) == n_params
        assert sum(1 for op in plan if op.startswith("MigrateOpt")) == n_params
        assert any("RebuildGroups" in op for op in plan)

    def test_shrink_preserves_placement_and_opt_state(self, dp2_tp4_state):
        t = flft.Shrink(axis_name="tp", new_size=2)
        result = t.apply(dp2_tp4_state)
        # Placement on tp axis is still Shard(dim=0); per-rank shard is bigger.
        p = result.new_state.layout.placement("layer.weight", "tp")
        assert isinstance(p, flft.Shard) and p.dim == 0
        # Opt state metadata for the parameter is still present and matches
        # the placement (C4).
        opt = result.new_state.optimizer_state["layer.weight"]
        assert opt.m_placement["tp"] == p


# ---------------------------------------------------------------------------
# Planner integration: Sharded TP failure -> Shrink, not CkptFallback
# ---------------------------------------------------------------------------


class TestPlannerOnSharded:
    def test_tp_loss_prefers_dp_drop_over_tp_shrink(self, dp2_tp4_state):
        """A 2D DP x TP failure has two recovery options:
          - DropUnit(dp, 0): cost = quiesce + split_pg, no data movement
          - Shrink(tp, 2): cost = same + Redistribute + MigrateOpt for every
            sharded parameter
        The cost model says DP-drop wins, and the planner should pick it.
        """
        planner = flft.Planner(policy=flft.Policy.default())
        failed = dp2_tp4_state.mesh.devices[0]
        plan = planner.plan(dp2_tp4_state, flft.Loss(device=failed))
        assert isinstance(plan, flft.DropUnit)
        assert plan.axis_name == "dp"
        # The post-state is C1..C5 valid.
        assert flft.validate(plan.apply(dp2_tp4_state).new_state).ok

    def test_tp_only_loss_picks_shrink_or_falls_back(self):
        """In a TP-only mesh there's no Replicated axis to drop; the only
        in-memory option is Shrink(tp, k-1). If that violates divisibility
        the planner falls back to CkptFallback."""
        st = make_state(
            mesh_shape=(4,),
            mesh_dim_names=("tp",),
            mesh_dim_types=(Sharded(),),
            tensors=[small_param("w", shape=(2048, 1024))],
            placements={("w", "tp"): flft.Shard(dim=0)},
        )
        planner = flft.Planner(policy=flft.Policy.default())
        failed = st.mesh.devices[0]
        plan = planner.plan(st, flft.Loss(device=failed))
        # 2048 % 3 != 0, so Shrink(tp, 3) is rejected -> CkptFallback wins.
        assert isinstance(plan, flft.CheckpointFallback)

    def test_tp_only_loss_picks_shrink_when_divisibility_holds(self):
        """Same as above but with shape divisible by 3: Shrink(tp, 3) is now
        feasible and beats CkptFallback on cost."""
        st = make_state(
            mesh_shape=(4,),
            mesh_dim_names=("tp",),
            mesh_dim_types=(Sharded(),),
            tensors=[small_param("w", shape=(12, 1024))],  # 12 % 3 == 0
            placements={("w", "tp"): flft.Shard(dim=0)},
        )
        planner = flft.Planner(policy=flft.Policy.default())
        failed = st.mesh.devices[0]
        plan = planner.plan(st, flft.Loss(device=failed))
        assert isinstance(plan, flft.Shrink)
        assert plan.axis_name == "tp"
        assert plan.new_size == 3
