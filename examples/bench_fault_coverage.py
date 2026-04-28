"""Tabulate which fault types each strategy can recover from.

This is a *static* compatibility table: given (mesh_config, fault_kind), which
recovery strategies have a valid plan?

The table is the qualitative complement to ``recovery_bench.py``'s wall-clock
numbers: even when CkptRestart can technically recover, the cost may be
unacceptable; conversely, both TorchFTDrop and FluidftPlanned are
millisecond-cheap on DP losses but TorchFTDrop has *no* TP/PP plan.

The output is a markdown table written to ``runs/plots/fault_coverage.md``.
No GPUs required; this is a pure-Python enumeration.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import fluidft as flft
from fluidft.compute.axes import Replicated, Sharded, Staged
from fluidft.observe.events import Loss


@dataclass
class Scenario:
    name: str
    description: str
    state_factory: callable
    fault_kind: str = "loss"
    failed_idx: int = 0


def small_param(fqn="weight", shape=(2048, 2048), dtype="float32"):
    return flft.TensorMeta(fqn=fqn, shape=shape, dtype=dtype, role="parameter")


def make_state(
    *,
    mesh_shape,
    mesh_dim_names,
    mesh_dim_types,
    tensors,
    placements=None,
):
    n = 1
    for size in mesh_shape:
        n *= size
    devices = [
        flft.Device(id=i, type="cuda", mem=16 * 1024**3, flops=8e12, node_id=0)
        for i in range(n)
    ]
    mesh = flft.TypedDeviceMesh(
        devices=devices,
        axes=[
            flft.Axis(name=name, size=size, type=axis_type)
            for name, size, axis_type in zip(
                mesh_dim_names, mesh_shape, mesh_dim_types
            )
        ],
    )
    layout = flft.Layout(mesh=mesh, pi=dict(placements or {}))
    state = flft.TrainingState(
        devices=list(devices),
        mesh=mesh,
        tensors=list(tensors),
        layout=layout,
        optimizer_state={},
    )
    state.optimizer_state = {}
    for tensor in state.tensors:
        meta = flft.OptimizerStateMeta(fqn=tensor.fqn)
        for axis in state.mesh.axes:
            placement = state.layout.placement(tensor.fqn, axis.name)
            meta.m_placement[axis.name] = placement
            meta.v_placement[axis.name] = placement
        state.optimizer_state[tensor.fqn] = meta
    return state


def _dp4():
    return make_state(
        mesh_shape=(4,), mesh_dim_names=("dp",), mesh_dim_types=(Replicated(),),
        tensors=[small_param("w", (16, 16))],
    )


def _tp4_div():
    return make_state(
        mesh_shape=(4,), mesh_dim_names=("tp",), mesh_dim_types=(Sharded(),),
        tensors=[small_param("w", (12, 12))],
        placements={("w", "tp"): flft.Shard(dim=0)},
    )


def _tp4_indiv():
    return make_state(
        mesh_shape=(4,), mesh_dim_names=("tp",), mesh_dim_types=(Sharded(),),
        tensors=[small_param("w", (2050, 16))],
        placements={("w", "tp"): flft.Shard(dim=0)},
    )


def _pp4():
    return make_state(
        mesh_shape=(4,), mesh_dim_names=("pp",),
        mesh_dim_types=(Staged(num_layers=8),),
        tensors=[small_param("w", (16, 16))],
    )


def _dp2_tp4_div():
    return make_state(
        mesh_shape=(2, 4), mesh_dim_names=("dp", "tp"),
        mesh_dim_types=(Replicated(), Sharded()),
        tensors=[small_param("w", (12, 16))],
        placements={("w", "tp"): flft.Shard(dim=0)},
    )


SCENARIOS = [
    Scenario("DP=4, single rank loss", "DP-only loss; cheap split",
             _dp4),
    Scenario("TP=4 div, single rank loss",
             "Shard divisibility holds; can shrink",
             _tp4_div),
    Scenario("TP=4 indiv, single rank loss",
             "Shard not divisible; ckpt fallback",
             _tp4_indiv),
    Scenario("PP=4, single rank loss",
             "Pipeline stage repartition",
             _pp4),
    Scenario("DPx2 TPx4, single rank loss",
             "2D mesh; cheap DP drop is preferred",
             _dp2_tp4_div),
]


def fluidft_verdict(state, ev) -> str:
    plan = flft.Planner(policy=flft.Policy.default()).plan(state, ev)
    if plan is None:
        return "NONE"
    if isinstance(plan, flft.CheckpointFallback):
        return "FALLBACK"
    return type(plan).__name__


def torchft_verdict(state, ev, scenario: Scenario) -> str:
    """TorchFT only recovers single-rank DP losses."""
    has_dp = any(a.type.name == "Replicated" for a in state.mesh.axes)
    if not has_dp:
        return "UNSUPPORTED"
    return "DropUnit(dp)"


def nvrx_verdict(state, ev, scenario: Scenario) -> str:
    """NVRx checkpoint restart works for *any* fault, but is expensive."""
    return "CkptRestart"


def main():
    out_dir = Path("runs/plots")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = ["| Scenario | Description | NVRx (ckpt restart) "
            "| TorchFT (DP drop) | fluidft (planner) |",
            "| --- | --- | :---: | :---: | :---: |"]
    for sc in SCENARIOS:
        state = sc.state_factory()
        failed = state.mesh.devices[sc.failed_idx]
        ev = Loss(device=failed)
        rows.append(
            f"| `{sc.name}` | {sc.description} | "
            f"{nvrx_verdict(state, ev, sc)} | "
            f"{torchft_verdict(state, ev, sc)} | "
            f"{fluidft_verdict(state, ev)} |"
        )
    text = "\n".join(rows) + "\n"
    out = out_dir / "fault_coverage.md"
    out.write_text(text)
    print(text)
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
