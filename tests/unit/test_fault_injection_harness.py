"""Parametrized fault-injection harness.

This file is a *table-driven* sweep over (mesh_config, fault_scenario,
expected_transition) tuples. Each row asserts:
  1. The planner picks a transition of the expected class on the expected axis.
  2. The chosen transition's apply() yields a state that satisfies C1..C5.
  3. The post-transition mesh shape matches the expected shrink/drop.

This complements the per-axis-type tests by being broad and structured: when
adding a new transition or axis variant, dropping a single row here is enough
to lock down its behavior across the planner.

No GPU is required; the planner operates on TrainingState dataclasses.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import pytest

import fluidft as flft
from fluidft.compute.axes import Replicated, Sharded, Staged
from fluidft.observe.events import Degrade, HealthOK, Join, Loss, NodeLoss

from _state_helpers import make_state, small_param


# ---------------------------------------------------------------------------
# Mesh builders (test-data factories)
# ---------------------------------------------------------------------------


def _devices(n: int, dpn: int = 2):
    return [
        flft.Device(
            id=i, type="cuda", mem=80 * 1024**3, flops=8e12, node_id=i // dpn,
        )
        for i in range(n)
    ]


@dataclass
class MeshConfig:
    name: str
    shape: tuple[int, ...]
    names: tuple[str, ...]
    types: tuple[Any, ...]
    tensor_shape: tuple[int, ...] = (16, 1024)
    placements: dict = field(default_factory=dict)
    devices_per_node: int = 2

    def build(self):
        n_devs = 1
        for s in self.shape:
            n_devs *= s
        return make_state(
            mesh_shape=self.shape,
            mesh_dim_names=self.names,
            mesh_dim_types=self.types,
            tensors=[small_param("layer.weight", shape=self.tensor_shape)],
            placements=self.placements,
            devices=_devices(n_devs, self.devices_per_node),
        )


@dataclass
class FaultScenario:
    name: str
    kind: str  # "loss" | "node_loss" | "degrade" | "join" | "health_ok"
    device_idxs: tuple[int, ...] = ()
    alpha: float = 1.0  # for degrade
    new_device_id: int = 999  # for join

    def build_event(self, state):
        devs = state.mesh.devices
        if self.kind == "loss":
            return Loss(device=devs[self.device_idxs[0]])
        if self.kind == "node_loss":
            chosen = [devs[i] for i in self.device_idxs]
            return NodeLoss(devices=chosen, node_id=chosen[0].node_id)
        if self.kind == "degrade":
            return Degrade(device=devs[self.device_idxs[0]], alpha=self.alpha)
        if self.kind == "join":
            d = flft.Device(
                id=self.new_device_id, type="cuda", mem=80 * 1024**3,
                flops=8e12, node_id=99,
            )
            return Join(device=d)
        if self.kind == "health_ok":
            return HealthOK(device=devs[self.device_idxs[0]])
        raise ValueError(f"unknown fault kind {self.kind}")


@dataclass
class Expectation:
    transition_cls: type | tuple[type, ...]
    axis_name: Optional[str] = None
    new_size: Optional[int] = None
    post_shape: Optional[dict[str, int]] = None  # e.g. {"dp": 1, "tp": 2}


# ---------------------------------------------------------------------------
# Test matrix
# ---------------------------------------------------------------------------

_DP4 = MeshConfig("dp4", (4,), ("dp",), (Replicated(),))
_TP4_div = MeshConfig(
    "tp4_div", (4,), ("tp",), (Sharded(),),
    tensor_shape=(12, 1024),  # 12 % 3 == 0
    placements={("layer.weight", "tp"): flft.Shard(dim=0)},
)
_TP4_indiv = MeshConfig(
    "tp4_indiv", (4,), ("tp",), (Sharded(),),
    tensor_shape=(2050, 1024),
    placements={("layer.weight", "tp"): flft.Shard(dim=0)},
)
_PP4 = MeshConfig("pp4", (4,), ("pp",), (Staged(num_layers=8),))
_DP2_TP4 = MeshConfig(
    "dp2_tp4", (2, 4), ("dp", "tp"), (Replicated(), Sharded()),
    tensor_shape=(16, 1024),
    placements={("layer.weight", "tp"): flft.Shard(dim=0)},
)
_DP2_PP2_TP2 = MeshConfig(
    "dp2_pp2_tp2", (2, 2, 2),
    ("dp", "pp", "tp"),
    (Replicated(), Staged(num_layers=8), Sharded()),
    tensor_shape=(16, 1024),
    placements={("layer.weight", "tp"): flft.Shard(dim=0)},
)
_DP1_TP4 = MeshConfig(
    "dp1_tp4", (1, 4), ("dp", "tp"), (Replicated(), Sharded()),
    tensor_shape=(12, 1024),
    placements={("layer.weight", "tp"): flft.Shard(dim=0)},
)


CASES = [
    # ----- Loss on a Replicated DP axis (1D) -----
    pytest.param(
        _DP4, FaultScenario("loss-dp2", "loss", (2,)),
        Expectation(flft.DropUnit, axis_name="dp", post_shape={"dp": 3}),
        id="dp4-loss-dp2-drop",
    ),
    # ----- Loss on a divisible Sharded TP axis -----
    pytest.param(
        _TP4_div, FaultScenario("loss-tp1", "loss", (1,)),
        Expectation(flft.Shrink, axis_name="tp", new_size=3, post_shape={"tp": 3}),
        id="tp4div-loss-tp1-shrink",
    ),
    # ----- Loss on indivisible Sharded TP -> CkptFallback -----
    pytest.param(
        _TP4_indiv, FaultScenario("loss-tp0", "loss", (0,)),
        Expectation(flft.CheckpointFallback),
        id="tp4indiv-loss-tp0-ckpt",
    ),
    # ----- Loss on a Staged PP axis (1D) -----
    pytest.param(
        _PP4, FaultScenario("loss-pp2", "loss", (2,)),
        Expectation(flft.RepartitionStage, axis_name="pp", post_shape={"pp": 3}),
        id="pp4-loss-pp2-repartition-stage",
    ),
    # ----- 2D DP x TP: DropUnit(dp) wins on cost -----
    pytest.param(
        _DP2_TP4, FaultScenario("loss-d0", "loss", (0,)),
        Expectation(flft.DropUnit, axis_name="dp", post_shape={"dp": 1, "tp": 4}),
        id="dp2tp4-loss-d0-drop",
    ),
    # ----- 3D DP x PP x TP: same -- DropUnit(dp) -----
    pytest.param(
        _DP2_PP2_TP2, FaultScenario("loss-0", "loss", (0,)),
        Expectation(flft.DropUnit, axis_name="dp",
                    post_shape={"dp": 1, "pp": 2, "tp": 2}),
        id="3d-loss-d0-drop",
    ),
    pytest.param(
        _DP2_PP2_TP2, FaultScenario("loss-7", "loss", (7,)),
        Expectation(flft.DropUnit, axis_name="dp",
                    post_shape={"dp": 1, "pp": 2, "tp": 2}),
        id="3d-loss-d7-drop",
    ),
    # ----- DP=1 mesh: must Shrink -----
    pytest.param(
        _DP1_TP4, FaultScenario("loss-0", "loss", (0,)),
        Expectation(flft.Shrink, axis_name="tp"),
        id="dp1tp4-loss-shrink",
    ),
    # ----- Mild Degrade on DP -> Rebalance -----
    pytest.param(
        _DP4, FaultScenario("deg-d2-mild", "degrade", (2,), alpha=0.9),
        Expectation(flft.Rebalance),
        id="dp4-degrade-mild-rebalance",
    ),
    # ----- HealthOK -> Rebalance with omega=1 -----
    pytest.param(
        _DP4, FaultScenario("healthok-d2", "health_ok", (2,)),
        Expectation(flft.Rebalance),
        id="dp4-healthok-rebalance",
    ),
    # ----- Join on DP -> Grow -----
    pytest.param(
        _DP4, FaultScenario("join", "join", new_device_id=42),
        Expectation(flft.Grow, axis_name="dp", new_size=5),
        id="dp4-join-grow",
    ),
    # ----- NodeLoss covering one dp position on 3D mesh keeps DP-drop -----
    # Devices 0,1 (node 0) are both dp=0,pp=0,tp=0/1 -> DropUnit(dp,0) is fine.
    pytest.param(
        _DP2_PP2_TP2, FaultScenario("nodeloss-d0d1", "node_loss", (0, 1)),
        Expectation(flft.DropUnit, axis_name="dp",
                    post_shape={"dp": 1, "pp": 2, "tp": 2}),
        id="3d-nodeloss-same-dp-drop",
    ),
]


@pytest.mark.parametrize("mesh_cfg,fault,expect", CASES)
def test_fault_injection_matrix(mesh_cfg, fault, expect):
    state = mesh_cfg.build()
    planner = flft.Planner(policy=flft.Policy.default())
    event = fault.build_event(state)

    plan = planner.plan(state, event)
    assert plan is not None, f"planner returned None for {mesh_cfg.name} / {fault.name}"

    # Class match
    assert isinstance(plan, expect.transition_cls), (
        f"{mesh_cfg.name}/{fault.name}: expected {expect.transition_cls!r}, "
        f"got {type(plan).__name__}"
    )

    # Axis name (when relevant)
    if expect.axis_name is not None and hasattr(plan, "axis_name"):
        assert plan.axis_name == expect.axis_name, (
            f"{mesh_cfg.name}/{fault.name}: expected axis "
            f"{expect.axis_name!r}, got {plan.axis_name!r}"
        )

    # New size
    if expect.new_size is not None and hasattr(plan, "new_size"):
        assert plan.new_size == expect.new_size

    # Apply and re-validate against C1..C5.
    if not isinstance(plan, flft.CheckpointFallback):
        result = plan.apply(state)
        new_state = result.new_state
        v = flft.validate(new_state)
        assert v.ok, (
            f"{mesh_cfg.name}/{fault.name}: post-state invalid -- {v.reason()}"
        )
        if expect.post_shape:
            for axis_name, expected_size in expect.post_shape.items():
                assert new_state.mesh.axis(axis_name).size == expected_size, (
                    f"{mesh_cfg.name}/{fault.name}: axis {axis_name!r} "
                    f"expected size {expected_size}, got "
                    f"{new_state.mesh.axis(axis_name).size}"
                )


# ---------------------------------------------------------------------------
# Sequential multi-fault: every recovery's post-state must be a valid input
# for the next fault.
# ---------------------------------------------------------------------------


def test_sequential_multi_fault_dp_axis_drains_to_size_one():
    """Repeatedly drop dp positions until the axis is size 1; each step must
    yield a C1..C5-valid state and the planner must keep finding DropUnit
    until the axis can no longer be shrunk."""
    state = _DP4.build()
    planner = flft.Planner(policy=flft.Policy.default())
    chain = []
    for _ in range(3):  # DP=4 -> 3 -> 2 -> 1
        failed = state.mesh.devices[0]
        plan = planner.plan(state, Loss(device=failed))
        assert isinstance(plan, flft.DropUnit), f"step {len(chain)}: got {plan}"
        chain.append(plan)
        state = plan.apply(state).new_state
        assert flft.validate(state).ok
    # DP=1 now: another loss has nothing to drop -> CkptFallback
    plan = planner.plan(state, Loss(device=state.mesh.devices[0]))
    assert isinstance(plan, flft.CheckpointFallback), (
        f"DP=1 with one device left should fall back to ckpt; got {plan}"
    )


def test_sequential_loss_then_join_on_dp():
    """Drop -> Grow round-trip on a DP axis: DP=4 -> 3 -> 4."""
    state = _DP4.build()
    planner = flft.Planner(policy=flft.Policy.default())

    plan = planner.plan(state, Loss(device=state.mesh.devices[1]))
    assert isinstance(plan, flft.DropUnit)
    state = plan.apply(state).new_state
    assert state.mesh.axis("dp").size == 3

    new_d = flft.Device(
        id=77, type="cuda", mem=80 * 1024**3, flops=8e12, node_id=5,
    )
    plan = planner.plan(state, Join(device=new_d))
    assert isinstance(plan, flft.Grow)
    assert plan.new_size == 4
    state = plan.apply(state).new_state
    assert state.mesh.axis("dp").size == 4
    assert flft.validate(state).ok
