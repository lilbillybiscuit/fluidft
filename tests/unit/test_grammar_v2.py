"""Tests for the v2 grammar surfaces."""

from __future__ import annotations

import pytest

import fluidft as flft
from fluidft.compute.axes import Replicated, Sharded, Staged
from fluidft.compute.cost import cost
from fluidft.compute.objects import COHORT, Local, Scoped, Subgroup, TypedDeviceMesh
from fluidft.backend.torch.ops import rebuild_cross_mesh_aggregation
from fluidft.compute.state import TrainingState, check_C1
from fluidft.compute.transitions import Grow, Shrink

from tests.unit._state_helpers import make_state, small_param


def _devs(n: int):
    return [
        flft.Device(id=i, type="cuda", mem=16 * (1024**3), flops=8e12, node_id=0)
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Pass 1a: shape_mode / Subgroup / Scope
# ---------------------------------------------------------------------------


def test_default_mesh_is_rectangular():
    mesh = TypedDeviceMesh(
        devices=_devs(8),
        axes=[
            flft.Axis(name="dp", size=4, type=Replicated()),
            flft.Axis(name="tp", size=2, type=Sharded()),
        ],
    )
    assert mesh.shape_mode == "rectangular"
    assert mesh.is_rectangular and not mesh.is_heterogeneous
    assert mesh.subgroups == []


def test_heterogeneous_mesh_requires_subgroups():
    devs = _devs(6)
    sg_a = Subgroup(devices=devs[:4], axis_sizes={"dp": 2, "tp": 2})
    sg_b = Subgroup(devices=devs[4:], axis_sizes={"dp": 1, "tp": 2})
    mesh = TypedDeviceMesh(
        devices=devs,
        axes=[
            flft.Axis(name="dp", size=3, type=Replicated()),
            flft.Axis(name="tp", size=2, type=Sharded()),
        ],
        shape_mode="heterogeneous",
        subgroups=[sg_a, sg_b],
        hetero_axis="dp",
    )
    assert mesh.is_heterogeneous
    assert len(mesh.subgroups) == 2
    assert mesh.hetero_axis == "dp"


def test_heterogeneous_mesh_rejects_missing_subgroups():
    with pytest.raises(ValueError):
        TypedDeviceMesh(
            devices=_devs(4),
            axes=[flft.Axis(name="dp", size=2, type=Replicated())],
            shape_mode="heterogeneous",
            subgroups=[],
        )


def test_scope_factories():
    assert COHORT.is_cohort()
    loc = Local({"tp": 0})
    assert loc.kind == "local" and not loc.is_cohort()
    assert dict(loc.positions_dict()) == {"tp": (0,)}
    sc = Scoped({"dp": [0, 2]})
    assert sc.kind == "scoped"
    assert dict(sc.positions_dict()) == {"dp": (0, 2)}


# ---------------------------------------------------------------------------
# Pass 1b: TrainingState.computation_graph
# ---------------------------------------------------------------------------


def test_training_state_carries_computation_graph():
    sentinel = object()
    state = make_state(
        mesh_shape=(2,),
        mesh_dim_names=("dp",),
        mesh_dim_types=(Replicated(),),
        tensors=[small_param("w", shape=(8, 8))],
    )
    state2 = TrainingState(
        devices=state.devices,
        mesh=state.mesh,
        tensors=state.tensors,
        layout=state.layout,
        optimizer_state=state.optimizer_state,
        micro_batch_size=state.micro_batch_size,
        computation_graph=sentinel,
    )
    assert state2.computation_graph is sentinel


# ---------------------------------------------------------------------------
# Pass 1c: shrink_mesh / grow_mesh API
# ---------------------------------------------------------------------------


def test_replicated_shrink_mesh_cohort():
    state = make_state(
        mesh_shape=(4,),
        mesh_dim_names=("dp",),
        mesh_dim_types=(Replicated(),),
        tensors=[small_param("w", shape=(8, 8))],
    )
    new_mesh = Replicated().shrink_mesh(state.mesh, "dp", 2)
    assert new_mesh.is_rectangular
    assert new_mesh.axis("dp").size == 2


def test_sharded_shrink_mesh_local_produces_heterogeneous():
    state = make_state(
        mesh_shape=(4, 2),
        mesh_dim_names=("dp", "tp"),
        mesh_dim_types=(Replicated(), Sharded()),
        tensors=[small_param("w", shape=(64, 64))],
        placements={("w", "tp"): flft.Shard(dim=0)},
    )
    new_mesh = Sharded().shrink_mesh(state.mesh, "tp", 1, Local({"dp": 0}))
    assert new_mesh.is_heterogeneous
    assert len(new_mesh.subgroups) >= 2


def test_staged_grow_mesh_cohort():
    state = make_state(
        mesh_shape=(2,),
        mesh_dim_names=("pp",),
        mesh_dim_types=(Staged(num_layers=8),),
        tensors=[small_param("w", shape=(8, 8))],
    )
    new_dev = flft.Device(
        id=99, type="cuda", mem=16 * (1024**3), flops=8e12, node_id=0
    )
    new_mesh = Staged(num_layers=8).grow_mesh(state.mesh, "pp", [new_dev])
    assert new_mesh.is_rectangular
    assert new_mesh.axis("pp").size == 3


# ---------------------------------------------------------------------------
# Pass 1d: scope plumbing
# ---------------------------------------------------------------------------


def test_shrink_default_scope_is_cohort():
    s = Shrink(axis_name="dp", new_size=2)
    assert s.scope.is_cohort()


def test_shrink_local_scope_appears_in_plan():
    state = make_state(
        mesh_shape=(4, 2),
        mesh_dim_names=("dp", "tp"),
        mesh_dim_types=(Replicated(), Sharded()),
        tensors=[small_param("w", shape=(64, 64))],
        placements={("w", "tp"): flft.Shard(dim=0)},
    )
    s = Shrink(axis_name="tp", new_size=1, scope=Local({"dp": 0}))
    plan = s.plan(state)
    assert any("Local" in op for op in plan)
    assert any("RebuildCrossMeshAggregation" in op for op in plan)


def test_grow_default_scope_is_cohort():
    devs = _devs(2)
    g = Grow(axis_name="dp", new_size=2, new_devices=devs)
    assert g.scope.is_cohort()


# ---------------------------------------------------------------------------
# Pass 2a: heterogeneous C1
# ---------------------------------------------------------------------------


def test_check_c1_heterogeneous_pass():
    devs = _devs(6)
    sg_a = Subgroup(devices=devs[:4], axis_sizes={"dp": 2, "tp": 2})
    sg_b = Subgroup(devices=devs[4:], axis_sizes={"dp": 1, "tp": 2})
    mesh = TypedDeviceMesh(
        devices=devs,
        axes=[
            flft.Axis(name="dp", size=3, type=Replicated()),
            flft.Axis(name="tp", size=2, type=Sharded()),
        ],
        shape_mode="heterogeneous",
        subgroups=[sg_a, sg_b],
        hetero_axis="dp",
    )
    t = small_param("w", shape=(64, 64))
    layout = flft.Layout(mesh=mesh, pi={("w", "tp"): flft.Shard(dim=0)})
    state = TrainingState(devices=devs, mesh=mesh, tensors=[t], layout=layout)
    assert check_C1(state) is None


def test_check_c1_heterogeneous_fail_on_indivisible_subgroup():
    devs = _devs(6)
    sg_a = Subgroup(devices=devs[:4], axis_sizes={"dp": 1, "tp": 4})
    sg_b = Subgroup(devices=devs[4:], axis_sizes={"dp": 1, "tp": 2})
    mesh = TypedDeviceMesh(
        devices=devs,
        axes=[
            flft.Axis(name="dp", size=2, type=Replicated()),
            flft.Axis(name="tp", size=4, type=Sharded()),
        ],
        shape_mode="heterogeneous",
        subgroups=[sg_a, sg_b],
        hetero_axis="dp",
    )
    t = small_param("w", shape=(10, 8))  # 10 % 4 != 0
    layout = flft.Layout(mesh=mesh, pi={("w", "tp"): flft.Shard(dim=0)})
    state = TrainingState(devices=devs, mesh=mesh, tensors=[t], layout=layout)
    err = check_C1(state)
    assert err is not None and "C1 (heterogeneous)" in err


# ---------------------------------------------------------------------------
# Pass 2b: rebuild_cross_mesh_aggregation
# ---------------------------------------------------------------------------


def test_rebuild_cross_mesh_aggregation_dry_run():
    devs = _devs(8)
    sg_a = Subgroup(devices=devs[:4], axis_sizes={"dp": 2, "tp": 2})
    sg_b = Subgroup(devices=devs[4:], axis_sizes={"dp": 2, "tp": 2})
    elapsed, agg = rebuild_cross_mesh_aggregation(
        [sg_a], [sg_b], dry_run=True,
    )
    assert agg is None
    assert elapsed >= 0.0


# ---------------------------------------------------------------------------
# Pass 2c: T_hetero
# ---------------------------------------------------------------------------


def test_t_hetero_zero_for_cohort_shrink():
    state = make_state(
        mesh_shape=(4, 2),
        mesh_dim_names=("dp", "tp"),
        mesh_dim_types=(Replicated(), Sharded()),
        tensors=[small_param("w", shape=(64, 64))],
        placements={("w", "tp"): flft.Shard(dim=0)},
    )
    cb = cost(Shrink(axis_name="tp", new_size=1), state)
    assert cb.hetero_s == 0.0


def test_t_hetero_positive_for_local_sharded_shrink():
    state = make_state(
        mesh_shape=(4, 2),
        mesh_dim_names=("dp", "tp"),
        mesh_dim_types=(Replicated(), Sharded()),
        tensors=[small_param("w", shape=(64, 64))],
        placements={("w", "tp"): flft.Shard(dim=0)},
    )
    cb = cost(
        Shrink(axis_name="tp", new_size=1, scope=Local({"dp": 0})), state,
    )
    assert cb.hetero_s > 0.0


def test_t_hetero_zero_for_replicated_axis_with_local():
    state = make_state(
        mesh_shape=(4,),
        mesh_dim_names=("dp",),
        mesh_dim_types=(Replicated(),),
        tensors=[small_param("w", shape=(8, 8))],
    )
    cb = cost(
        Shrink(axis_name="dp", new_size=2, scope=Local({"dp": 0})), state,
    )
    assert cb.hetero_s == 0.0


# ---------------------------------------------------------------------------
# Pass 2d: planner scope-aware enumeration
# ---------------------------------------------------------------------------


def test_planner_default_propagate_yields_only_cohort_shrink():
    state = make_state(
        mesh_shape=(4,),
        mesh_dim_names=("dp",),
        mesh_dim_types=(Replicated(),),
        tensors=[small_param("w", shape=(8, 8))],
    )
    planner = flft.Planner(policy=flft.Policy.default())
    failed = state.devices[0]
    cands = list(planner._enumerate(state, flft.Loss(device=failed)))
    shrinks = [c for c in cands if isinstance(c, Shrink)]
    assert all(c.scope.is_cohort() for c in shrinks)


def test_planner_local_propagate_yields_local_shrink():
    state = make_state(
        mesh_shape=(4, 2),
        mesh_dim_names=("dp", "tp"),
        mesh_dim_types=(Replicated(), Sharded()),
        tensors=[small_param("w", shape=(64, 64))],
        placements={("w", "tp"): flft.Shard(dim=0)},
    )
    pol = flft.Policy(
        axes={"tp": flft.AxisPolicy(name="tp", propagate="local")},
    )
    planner = flft.Planner(policy=pol)
    failed = state.devices[0]
    cands = list(planner._enumerate(state, flft.Loss(device=failed)))
    tp_shrinks = [
        c for c in cands if isinstance(c, Shrink) and c.axis_name == "tp"
    ]
    has_cohort = any(c.scope.is_cohort() for c in tp_shrinks)
    has_local = any(c.scope.kind == "local" for c in tp_shrinks)
    assert has_cohort and has_local
