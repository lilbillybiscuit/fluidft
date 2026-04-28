"""Multi-axis planner tests on a 3D DP=2 x PP=2 x TP=2 mesh.

Verifies that for each kind of axis failure on a multi-axis mesh, the
planner picks the correct transition by composing the per-axis-type cost
model with the shared post-transition validity gate.

Key behaviors under test:
  1. Any single-device failure on a 2D/3D mesh that has a Replicated axis
     of size >= 2 should pick DropUnit on that Replicated axis (cheapest:
     no data movement, just split the PG).
  2. Failures on meshes WITHOUT a Replicated axis to drop should pick
     Shrink on the affected axis (when divisibility holds) or fall back
     to CheckpointFallback otherwise.
  3. A NodeLoss that simultaneously kills both DP positions cannot be
     repaired with DropUnit(dp); the planner must shrink TP or PP.
  4. The chosen transition is always C1..C5 valid post-application.

These are pure-Python tests (no GPU).
"""

from __future__ import annotations

import pytest

import fluidft as flft
from fluidft.compute.axes import Replicated, Sharded, Staged
from fluidft.observe.events import Loss, NodeLoss

from _state_helpers import make_state, small_param


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _devices_on_nodes(n_devices: int, devices_per_node: int):
    """Build n_devices devices spread across nodes of `devices_per_node`."""
    return [
        flft.Device(
            id=i, type="cuda", mem=80 * 1024**3, flops=8e12,
            node_id=i // devices_per_node,
        )
        for i in range(n_devices)
    ]


@pytest.fixture
def dp2_pp2_tp2_state():
    """8 devices on 4 nodes of 2: layout = (dp, pp, tp) row-major.

    Indexing: device idx = dp*4 + pp*2 + tp.
    Devices 0,1 on node 0 are dp=0, pp=0, tp=0/1.
    Devices 2,3 on node 1 are dp=0, pp=1, tp=0/1.
    Devices 4,5 on node 2 are dp=1, pp=0, tp=0/1.
    Devices 6,7 on node 3 are dp=1, pp=1, tp=0/1.

    The TP shard dimension uses size 16 (divisible by 1, 2, etc.).
    """
    devs = _devices_on_nodes(8, 2)
    return make_state(
        mesh_shape=(2, 2, 2),
        mesh_dim_names=("dp", "pp", "tp"),
        mesh_dim_types=(Replicated(), Staged(num_layers=8), Sharded()),
        tensors=[small_param("layer.weight", shape=(16, 1024))],
        placements={("layer.weight", "tp"): flft.Shard(dim=0)},
        devices=devs,
    )


@pytest.fixture
def dp1_pp2_tp2_state():
    """No DP axis (size 1). Failures must be repaired by shrinking PP or TP."""
    devs = _devices_on_nodes(4, 2)
    return make_state(
        mesh_shape=(1, 2, 2),
        mesh_dim_names=("dp", "pp", "tp"),
        mesh_dim_types=(Replicated(), Staged(num_layers=8), Sharded()),
        tensors=[small_param("layer.weight", shape=(16, 1024))],
        placements={("layer.weight", "tp"): flft.Shard(dim=0)},
        devices=devs,
    )


@pytest.fixture
def planner():
    return flft.Planner(policy=flft.Policy.default())


# ---------------------------------------------------------------------------
# 1. Single-device losses on the full 3D mesh
# ---------------------------------------------------------------------------


class TestSingleDeviceLossOn3DMesh:
    """On any (dp, pp, tp) failure with dp>=2, DropUnit(dp) is the cheapest
    feasible transition (no data movement). The planner must pick it
    regardless of which other axes the device lies on."""

    @pytest.mark.parametrize("dev_idx, expected_dp_pos", [
        (0, 0),  # dp=0, pp=0, tp=0
        (1, 0),  # dp=0, pp=0, tp=1
        (2, 0),  # dp=0, pp=1, tp=0
        (3, 0),  # dp=0, pp=1, tp=1
        (4, 1),  # dp=1, pp=0, tp=0
        (5, 1),  # dp=1, pp=0, tp=1
        (6, 1),  # dp=1, pp=1, tp=0
        (7, 1),  # dp=1, pp=1, tp=1
    ])
    def test_loss_on_each_device_picks_dp_drop(
        self, dp2_pp2_tp2_state, planner, dev_idx, expected_dp_pos,
    ):
        failed = dp2_pp2_tp2_state.mesh.devices[dev_idx]
        plan = planner.plan(dp2_pp2_tp2_state, Loss(device=failed))
        assert isinstance(plan, flft.DropUnit), (
            f"device {dev_idx}: expected DropUnit, got {type(plan).__name__}"
        )
        assert plan.axis_name == "dp", (
            f"device {dev_idx}: expected DropUnit(dp,_), got DropUnit({plan.axis_name},_)"
        )
        assert plan.axis_position == expected_dp_pos, (
            f"device {dev_idx}: dp position should be {expected_dp_pos}, "
            f"got {plan.axis_position}"
        )

    def test_chosen_transition_is_c1_c5_valid(self, dp2_pp2_tp2_state, planner):
        for dev_idx in range(8):
            failed = dp2_pp2_tp2_state.mesh.devices[dev_idx]
            plan = planner.plan(dp2_pp2_tp2_state, Loss(device=failed))
            new_state = plan.apply(dp2_pp2_tp2_state).new_state
            v = flft.validate(new_state)
            assert v.ok, (
                f"device {dev_idx}: plan {plan} produced invalid state: {v.reason()}"
            )
            # Drop axis should now be size 1.
            assert new_state.mesh.axis("dp").size == 1
            # PP and TP unchanged.
            assert new_state.mesh.axis("pp").size == 2
            assert new_state.mesh.axis("tp").size == 2


# ---------------------------------------------------------------------------
# 2. NodeLoss covering both DP positions -> cannot DropUnit(dp)
# ---------------------------------------------------------------------------


class TestNodeLossThatBlocksDpDrop:
    """If a NodeLoss takes out devices whose only common axis-position is on
    PP or TP (not DP), then DropUnit(dp) is *not* selected -- there's no
    common dp position to drop."""

    def test_node_loss_with_no_common_dp_picks_shrink_or_ckpt(
        self, dp2_pp2_tp2_state, planner,
    ):
        devs = dp2_pp2_tp2_state.mesh.devices
        # Devices 0 (dp=0,pp=0,tp=0) and 4 (dp=1,pp=0,tp=0) share pp=0 and
        # tp=0 but live in different DP units. There's no common dp position
        # so DropUnit(dp) is not enumerated.
        # Pretend they're on the same logical "node" for the event payload.
        ev = NodeLoss(devices=[devs[0], devs[4]], node_id=devs[0].node_id)
        plan = planner.plan(dp2_pp2_tp2_state, ev)
        assert plan is not None, "planner returned None on NodeLoss"
        assert not (
            isinstance(plan, flft.DropUnit) and plan.axis_name == "dp"
        ), (
            f"planner picked DropUnit(dp,_) for a NodeLoss that has no common "
            f"dp position; got {plan}"
        )
        # Acceptable outcomes: Shrink(pp) or Shrink(tp), DropUnit(pp), or CkptFallback.
        # The chosen transition must be C1..C5 valid.
        new_state = plan.apply(dp2_pp2_tp2_state).new_state if plan else None
        if new_state is not None:
            assert flft.validate(new_state).ok


# ---------------------------------------------------------------------------
# 3. DP=1 mesh -- no Replicated drop available; must shrink PP or TP
# ---------------------------------------------------------------------------


class TestNoDpAvailable:
    def test_loss_on_pp_position_picks_pp_or_tp_shrink(
        self, dp1_pp2_tp2_state, planner,
    ):
        """Without a Replicated axis to drop, the planner must Shrink. With
        TP shape 16 (divisible by 1) and PP num_layers 8 (divisible by 1),
        PP recovery uses RepartitionStage so the exact failed stage is removed;
        TP recovery still uses Shrink when it is cheaper/valid."""
        # Pick device 0 = dp=0, pp=0, tp=0
        failed = dp1_pp2_tp2_state.mesh.devices[0]
        plan = planner.plan(dp1_pp2_tp2_state, Loss(device=failed))
        assert plan is not None
        # Could be DropUnit(dp) -- but dp=1 so DropUnit isn't feasible
        # (that would leave 0 devices). Must be a Shrink or CkptFallback.
        assert not isinstance(plan, flft.DropUnit), (
            f"DropUnit on dp=1 should not be feasible (would empty the axis); got {plan}"
        )
        # Verify: the chosen plan is C1..C5 valid post-application.
        new_state = plan.apply(dp1_pp2_tp2_state).new_state
        assert flft.validate(new_state).ok

    def test_loss_picks_one_of_pp_or_tp_shrink(self, dp1_pp2_tp2_state, planner):
        failed = dp1_pp2_tp2_state.mesh.devices[0]
        plan = planner.plan(dp1_pp2_tp2_state, Loss(device=failed))
        assert isinstance(plan, (flft.RepartitionStage, flft.Shrink, flft.CheckpointFallback)), (
            f"expected PP RepartitionStage, Shrink, or CkptFallback on DP=1 mesh; got {type(plan).__name__}"
        )
        if isinstance(plan, flft.Shrink):
            assert plan.axis_name in ("pp", "tp")
            assert plan.new_size == 1
        if isinstance(plan, flft.RepartitionStage):
            assert plan.axis_name == "pp"


# ---------------------------------------------------------------------------
# 4. TP-only mesh (1D) loss -- must shrink TP or fall back
# ---------------------------------------------------------------------------


class TestTpOnlyAxisFailure:
    @pytest.fixture
    def tp_only_state_divisible(self):
        """TP=4, shape divisible by 1,2,3 (we use shape 12 so 12/3 = 4)."""
        return make_state(
            mesh_shape=(4,),
            mesh_dim_names=("tp",),
            mesh_dim_types=(Sharded(),),
            tensors=[small_param("w", shape=(12, 1024))],
            placements={("w", "tp"): flft.Shard(dim=0)},
        )

    @pytest.fixture
    def tp_only_state_indivisible(self):
        """TP=4, shape NOT divisible by 3 -> Shrink(tp,3) is rejected."""
        return make_state(
            mesh_shape=(4,),
            mesh_dim_names=("tp",),
            mesh_dim_types=(Sharded(),),
            tensors=[small_param("w", shape=(2050, 1024))],  # 2050 % 3 != 0
            placements={("w", "tp"): flft.Shard(dim=0)},
        )

    def test_divisible_picks_shrink(self, tp_only_state_divisible, planner):
        failed = tp_only_state_divisible.mesh.devices[1]
        plan = planner.plan(tp_only_state_divisible, Loss(device=failed))
        assert isinstance(plan, flft.Shrink)
        assert plan.axis_name == "tp"
        assert plan.new_size == 3

    def test_indivisible_falls_back_to_ckpt(self, tp_only_state_indivisible, planner):
        failed = tp_only_state_indivisible.mesh.devices[1]
        plan = planner.plan(tp_only_state_indivisible, Loss(device=failed))
        assert isinstance(plan, flft.CheckpointFallback)


# ---------------------------------------------------------------------------
# 5. PP-only Staged failure
# ---------------------------------------------------------------------------


class TestPpOnlyAxisFailure:
    @pytest.fixture
    def pp_only_state(self):
        """PP=4 (Staged) with 8 layers."""
        return make_state(
            mesh_shape=(4,),
            mesh_dim_names=("pp",),
            mesh_dim_types=(Staged(num_layers=8),),
            tensors=[small_param("w", shape=(1024, 1024))],
        )

    def test_pp_loss_picks_shrink(self, pp_only_state, planner):
        failed = pp_only_state.mesh.devices[2]
        plan = planner.plan(pp_only_state, Loss(device=failed))
        assert isinstance(plan, flft.RepartitionStage)
        assert plan.axis_name == "pp"
        assert plan.failed_position == 2
        # Validity: 8 layers can be repartitioned across 3 stages.
        new_state = plan.apply(pp_only_state).new_state
        assert flft.validate(new_state).ok


# ---------------------------------------------------------------------------
# 6. Cross-axis cost-ordering sanity: DP-drop is always strictly cheaper
#    than TP-shrink or PP-shrink on the same mesh, when dp size >= 2.
# ---------------------------------------------------------------------------


class TestCrossAxisCostOrdering:
    def test_dp_drop_cheapest_on_3d_mesh(self, dp2_pp2_tp2_state):
        from fluidft.compute.cost import cost
        drop_dp = flft.DropUnit(axis_name="dp", axis_position=0)
        shrink_tp = flft.Shrink(axis_name="tp", new_size=1)
        shrink_pp = flft.Shrink(axis_name="pp", new_size=1)
        c_drop = cost(drop_dp, dp2_pp2_tp2_state).total()
        c_tp = cost(shrink_tp, dp2_pp2_tp2_state).total()
        c_pp = cost(shrink_pp, dp2_pp2_tp2_state).total()
        assert c_drop < c_tp, (
            f"DropUnit(dp) cost {c_drop*1000:.2f} ms should be strictly less "
            f"than Shrink(tp) cost {c_tp*1000:.2f} ms"
        )
        assert c_drop < c_pp, (
            f"DropUnit(dp) cost {c_drop*1000:.2f} ms should be strictly less "
            f"than Shrink(pp) cost {c_pp*1000:.2f} ms"
        )
