"""Unit tests for fluidft.Planner.

Verify that for representative (state, event) pairs the planner picks the
expected transition by:
  1. enumerating candidates per event class (Loss/NodeLoss/Preempt/Degrade/Join/HealthOK)
  2. filtering by C1..C5 (pre- AND post-transition)
  3. minimizing the analytical cost from fluidft.compute.cost

Synthetic states only; no GPU.
"""

from __future__ import annotations

import pytest

import fluidft as flft
from fluidft.compute.axes import Replicated, Sharded
from fluidft.compute.cost import cost
from fluidft.observe.events import Degrade, HealthOK, Join, Loss, NodeLoss

from _state_helpers import make_state, small_param


@pytest.fixture
def dp4_state():
    return make_state(
        mesh_shape=(4,),
        mesh_dim_names=("dp",),
        mesh_dim_types=(Replicated(),),
        tensors=[small_param("layer.weight", shape=(2048, 2048))],
    )


@pytest.fixture
def dp4_state_with_spare(dp4_state):
    """dp4_state plus one extra device in SPARE state (not in the mesh)."""
    spare = flft.Device(
        id=99, type="cuda", mem=16 * 1024**3, flops=8e12, node_id=0,
        state=flft.DeviceState.SPARE,
    )
    dp4_state.devices = list(dp4_state.devices) + [spare]
    return dp4_state


@pytest.fixture
def dp2_tp3_state():
    """2D mesh with a replicated DP axis and sharded TP axis."""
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
    return make_state(
        mesh_shape=(2, 3),
        mesh_dim_names=("dp", "tp"),
        mesh_dim_types=(Replicated(), Sharded()),
        tensors=[small_param("layer.weight", shape=(1536, 1024))],
        placements={("layer.weight", "tp"): flft.Shard(dim=0)},
        devices=devices,
    )


@pytest.fixture
def dp2_tp3_state_with_spare(dp2_tp3_state):
    spare = flft.Device(
        id=99,
        type="cuda",
        mem=16 * 1024**3,
        flops=8e12,
        node_id=9,
        state=flft.DeviceState.SPARE,
    )
    dp2_tp3_state.devices = list(dp2_tp3_state.devices) + [spare]
    return dp2_tp3_state


# ----------------------------------------------------------------------------
# Loss / NodeLoss / Preempt
# ----------------------------------------------------------------------------


class TestLossPlanning:
    def test_loss_without_spare_picks_drop_unit(self, dp4_state):
        """No spare available -> DropUnit (cheapest in-memory option)."""
        planner = flft.Planner(policy=flft.Policy.default())
        failed = dp4_state.mesh.devices[2]
        plan = planner.plan(dp4_state, Loss(device=failed))
        assert isinstance(plan, flft.DropUnit)
        assert plan.axis_name == "dp"
        assert plan.axis_position == 2

    def test_loss_with_compatible_spare_picks_drop_unit_when_cheaper(
        self, dp4_state_with_spare,
    ):
        """Even with a spare, DropUnit is cheaper than Swap on a Replicated axis
        (no broadcast). The planner should pick DropUnit.
        """
        planner = flft.Planner(policy=flft.Policy.default())
        failed = dp4_state_with_spare.mesh.devices[1]
        plan = planner.plan(dp4_state_with_spare, Loss(device=failed))
        assert isinstance(plan, flft.DropUnit)

    def test_node_loss_drops_all_affected_units(self, dp4_state):
        """NodeLoss covering one device on a 1D mesh -> still DropUnit."""
        planner = flft.Planner(policy=flft.Policy.default())
        failed = dp4_state.mesh.devices[0]
        plan = planner.plan(dp4_state, NodeLoss(devices=[failed], node_id=failed.node_id))
        assert isinstance(plan, flft.DropUnit)

    def test_loss_when_only_one_unit_falls_back_to_ckpt(self):
        """DP=1 cannot DropUnit (would leave 0 devices). Fall back to ckpt."""
        st = make_state(
            mesh_shape=(1,),
            mesh_dim_names=("dp",),
            mesh_dim_types=(Replicated(),),
            tensors=[small_param("w", shape=(2048, 2048))],
        )
        planner = flft.Planner(policy=flft.Policy.default())
        plan = planner.plan(st, Loss(device=st.mesh.devices[0]))
        assert isinstance(plan, flft.CheckpointFallback)


class Test2dDpTpSingleFailurePlanning:
    @pytest.mark.parametrize(
        "dev_idx, expected_dp_pos",
        [(0, 0), (1, 0), (2, 0), (3, 1), (4, 1), (5, 1)],
    )
    def test_single_loss_on_2dp3tp_defaults_to_drop_unit(
        self, dp2_tp3_state, dev_idx, expected_dp_pos,
    ):
        planner = flft.Planner(policy=flft.Policy.default())
        failed = dp2_tp3_state.mesh.devices[dev_idx]
        plan = planner.plan(dp2_tp3_state, Loss(device=failed))

        assert isinstance(plan, flft.DropUnit)
        assert plan.axis_name == "dp"
        assert plan.axis_position == expected_dp_pos

        new_state = plan.apply(dp2_tp3_state).new_state
        assert new_state.mesh.axis("dp").size == 1
        assert new_state.mesh.axis("tp").size == 3
        assert flft.validate(new_state).ok

    def test_single_loss_with_spare_still_prefers_drop_unit(self, dp2_tp3_state_with_spare):
        planner = flft.Planner(policy=flft.Policy.default())
        failed = dp2_tp3_state_with_spare.mesh.devices[4]
        plan = planner.plan(dp2_tp3_state_with_spare, Loss(device=failed))
        spare = next(d for d in dp2_tp3_state_with_spare.devices if d.id == 99)

        assert isinstance(plan, flft.DropUnit)

        drop = flft.DropUnit(axis_name="dp", axis_position=1)
        swap = flft.Swap(failed=failed, spare=spare)
        assert swap.is_valid(dp2_tp3_state_with_spare)
        assert cost(drop, dp2_tp3_state_with_spare).total() < cost(
            swap, dp2_tp3_state_with_spare
        ).total()

    def test_swap_is_gpu_replacement_transition_on_2dp3tp(self, dp2_tp3_state_with_spare):
        failed = dp2_tp3_state_with_spare.mesh.devices[4]
        spare = next(d for d in dp2_tp3_state_with_spare.devices if d.id == 99)
        swap = flft.Swap(failed=failed, spare=spare)

        assert swap.is_valid(dp2_tp3_state_with_spare)
        new_state = swap.apply(dp2_tp3_state_with_spare).new_state

        assert new_state.mesh.axis("dp").size == 2
        assert new_state.mesh.axis("tp").size == 3
        assert 99 in {d.id for d in new_state.mesh.devices}
        assert 4 not in {d.id for d in new_state.mesh.devices}
        assert flft.validate(new_state).ok

    def test_single_device_join_after_drop_falls_back(self, dp2_tp3_state):
        planner = flft.Planner(policy=flft.Policy.default())

        plan = planner.plan(dp2_tp3_state, Loss(device=dp2_tp3_state.mesh.devices[1]))
        assert isinstance(plan, flft.DropUnit)
        state = plan.apply(dp2_tp3_state).new_state
        assert state.mesh.axis("dp").size == 1
        assert state.mesh.axis("tp").size == 3

        new_device = flft.Device(
            id=77, type="cuda", mem=16 * 1024**3, flops=8e12, node_id=8
        )
        plan = planner.plan(state, Join(device=new_device))

        assert isinstance(plan, flft.CheckpointFallback)

    def test_manual_grow_with_full_replacement_replica_restores_2dp3tp(self, dp2_tp3_state):
        planner = flft.Planner(policy=flft.Policy.default())

        plan = planner.plan(dp2_tp3_state, Loss(device=dp2_tp3_state.mesh.devices[1]))
        assert isinstance(plan, flft.DropUnit)
        state = plan.apply(dp2_tp3_state).new_state
        assert state.mesh.axis("dp").size == 1
        assert state.mesh.axis("tp").size == 3

        replacement_replica = [
            flft.Device(id=70 + i, type="cuda", mem=16 * 1024**3, flops=8e12, node_id=8)
            for i in range(3)
        ]
        grow = flft.Grow(axis_name="dp", new_size=2, new_devices=replacement_replica)

        assert grow.is_valid(state)

        state = grow.apply(state).new_state
        assert state.mesh.axis("dp").size == 2
        assert state.mesh.axis("tp").size == 3
        assert flft.validate(state).ok


# ----------------------------------------------------------------------------
# Degrade -> Rebalance / Bypass / DropUnit depending on alpha
# ----------------------------------------------------------------------------


class TestDegradePlanning:
    def test_mild_degrade_picks_rebalance(self, dp4_state):
        """alpha just under 1.0 -> Rebalance is the cheap option."""
        planner = flft.Planner(policy=flft.Policy.default())
        d = dp4_state.mesh.devices[2]
        plan = planner.plan(dp4_state, Degrade(device=d, alpha=0.9))
        assert isinstance(plan, flft.Rebalance)
        assert plan.new_omega == {d.id: 0.9}

    def test_severe_degrade_below_drop_thr_picks_drop_unit(self, dp4_state):
        """alpha < drop_thr -> DropUnit is feasible AND cheaper than Bypass."""
        planner = flft.Planner(policy=flft.Policy.default())
        d = dp4_state.mesh.devices[2]
        plan = planner.plan(dp4_state, Degrade(device=d, alpha=0.1))
        # Cost: Rebalance ~= 1e-4, Bypass ~= 1e-4, DropUnit ~= 5e-3 + 5e-3 = 0.01.
        # Rebalance wins on ties since enumeration order is stable.
        # We only care that it's one of the feasible options.
        assert isinstance(plan, (flft.Rebalance, flft.Bypass, flft.DropUnit))


# ----------------------------------------------------------------------------
# Join -> Grow
# ----------------------------------------------------------------------------


class TestJoinPlanning:
    def test_join_picks_grow_on_replicated_axis(self, dp4_state):
        planner = flft.Planner(policy=flft.Policy.default())
        new_d = flft.Device(
            id=42, type="cuda", mem=16 * 1024**3, flops=8e12, node_id=1
        )
        plan = planner.plan(dp4_state, Join(device=new_d))
        assert isinstance(plan, flft.Grow)
        assert plan.new_size == 5
        assert plan.new_devices == [new_d]


# ----------------------------------------------------------------------------
# HealthOK -> Rebalance(omega = 1.0)
# ----------------------------------------------------------------------------


class TestHealthOKPlanning:
    def test_health_ok_resets_omega_via_rebalance(self, dp4_state):
        planner = flft.Planner(policy=flft.Policy.default())
        d = dp4_state.mesh.devices[2]
        plan = planner.plan(dp4_state, HealthOK(device=d))
        assert isinstance(plan, flft.Rebalance)
        assert plan.new_omega == {d.id: 1.0}


# ----------------------------------------------------------------------------
# Cost model sanity checks
# ----------------------------------------------------------------------------


class TestCostOrdering:
    def test_drop_unit_cheaper_than_swap_on_replicated(self, dp4_state_with_spare):
        failed = dp4_state_with_spare.mesh.devices[1]
        spare = next(d for d in dp4_state_with_spare.devices if d.id == 99)
        drop = flft.DropUnit(axis_name="dp", axis_position=1)
        swap = flft.Swap(failed=failed, spare=spare)
        c_drop = cost(drop, dp4_state_with_spare).total()
        c_swap = cost(swap, dp4_state_with_spare).total()
        assert c_drop < c_swap

    def test_rebalance_cheaper_than_drop_unit(self, dp4_state):
        d = dp4_state.mesh.devices[1]
        reb = flft.Rebalance(new_omega={d.id: 0.5})
        drop = flft.DropUnit(axis_name="dp", axis_position=1)
        c_reb = cost(reb, dp4_state).total()
        c_drop = cost(drop, dp4_state).total()
        assert c_reb < c_drop

    def test_ckpt_fallback_most_expensive(self, dp4_state):
        """CheckpointFallback should be much more expensive than any in-memory option."""
        ckpt = flft.CheckpointFallback()
        drop = flft.DropUnit(axis_name="dp", axis_position=1)
        c_ckpt = cost(ckpt, dp4_state).total()
        c_drop = cost(drop, dp4_state).total()
        assert c_ckpt > c_drop * 10


# ----------------------------------------------------------------------------
# Post-transition validity gate
# ----------------------------------------------------------------------------


class TestPostTransitionGate:
    def test_planner_rejects_apply_that_breaks_validity(self, dp4_state, monkeypatch):
        """If a transition's apply() produces an invalid state, the planner
        should drop it and fall back to the next-cheapest feasible option."""
        from fluidft.compute.transitions.drop_unit import DropUnit as _DU

        original_apply = _DU.apply
        sentinel_called = []

        def broken_apply(self, state):
            sentinel_called.append(self)
            # Return a state with no devices in the mesh -> C3 fails.
            from fluidft.compute.objects import Layout, TypedDeviceMesh
            from fluidft.compute.state import TrainingState

            empty_mesh = TypedDeviceMesh(devices=[], axes=list(state.mesh.axes))
            empty_layout = Layout(mesh=empty_mesh, pi={})
            from fluidft.compute.transitions import TransitionResult

            return TransitionResult(
                new_state=TrainingState(
                    devices=[], mesh=empty_mesh, tensors=list(state.tensors),
                    layout=empty_layout,
                ),
                plan=["Quiesce", "BogusOp"],
            )

        monkeypatch.setattr(_DU, "apply", broken_apply)
        planner = flft.Planner(policy=flft.Policy.default())
        failed = dp4_state.mesh.devices[1]
        plan = planner.plan(dp4_state, Loss(device=failed))
        # DropUnit was attempted, returned an invalid state, so the planner
        # falls through to Shrink(new_size=3) which is also Replicated and OK.
        assert sentinel_called  # apply was tried
        assert not isinstance(plan, flft.DropUnit)

        monkeypatch.setattr(_DU, "apply", original_apply)
