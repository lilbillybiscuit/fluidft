"""Built-in FluidFT planner scenario matrix.

The simulator is intentionally framework-neutral. It validates the control
plane contract for DP/TP/PP/CP/EP faults without pretending that every live
transition is executable in PyTorch v0.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from fluidft.api.policy import Allow, BundleAdmission, RecoveryPolicy
from fluidft.core.state import (
    Axis,
    CheckpointRecord,
    CheckpointRegistry,
    CheckpointStatus,
    Device,
    DeviceState,
    LayoutState,
    MeshSpec,
    Organization,
    RealizationSpec,
    RecoverySource,
    ResourceEvent,
    SourceTable,
    StorageRef,
    simple_dp_state,
)
from fluidft.planner import recover


@dataclass(frozen=True)
class ScenarioSpec:
    id: str
    description: str
    axes: dict[str, int]
    realizations: tuple[RealizationSpec, ...]
    event: ResourceEvent
    backend_features: frozenset[str] = frozenset()
    committed_checkpoint: bool = False
    spare_count: int = 0
    missing_sources: tuple[str, ...] = ()
    policy_metadata: dict[str, Any] | None = None
    min_axes: dict[str, int] | None = None


DEFAULT_REALIZATIONS = (
    RealizationSpec("dp0", "data_parallel", ("dp",)),
    RealizationSpec("tp0", "tensor_parallel", ("tp",)),
    RealizationSpec("pp0", "pipeline_parallel", ("pp",)),
    RealizationSpec("cp0", "context_parallel", ("cp",)),
    RealizationSpec("ep0", "expert_parallel", ("ep",)),
)


def built_in_scenarios() -> tuple[ScenarioSpec, ...]:
    return (
        ScenarioSpec(
            id="slow_dp_replica",
            description="Slow DP replica should continuously rebalance work.",
            axes={"dp": 4},
            realizations=(RealizationSpec("dp0", "data_parallel", ("dp",)),),
            event=ResourceEvent.degrade("1", 0.5),
        ),
        ScenarioSpec(
            id="severe_slow_dp_replica",
            description="Severe DP slowdown should bypass for a bounded window.",
            axes={"dp": 4},
            realizations=(RealizationSpec("dp0", "data_parallel", ("dp",)),),
            event=ResourceEvent.degrade("1", 0.1),
            policy_metadata={"bypass_alpha_threshold": 0.2},
        ),
        ScenarioSpec(
            id="dp_replica_failure_no_spare",
            description="DP rank loss without live group mutation falls back to committed checkpoint.",
            axes={"dp": 4},
            realizations=(RealizationSpec("dp0", "data_parallel", ("dp",)),),
            event=ResourceEvent.loss("3"),
            committed_checkpoint=True,
        ),
        ScenarioSpec(
            id="dp_replica_failure_spare_exists",
            description="A compatible spare can be selected when PyTorch advertises state copy and group rebuild.",
            axes={"dp": 4},
            realizations=(RealizationSpec("dp0", "data_parallel", ("dp",)),),
            event=ResourceEvent.loss("3"),
            backend_features=frozenset({"live_group_rebuild", "state_copy"}),
            committed_checkpoint=True,
            spare_count=1,
        ),
        ScenarioSpec(
            id="tp_rank_failure_state_recoverable",
            description="Experimental DTensor TP reshard is selectable only when the backend advertises it.",
            axes={"dp": 2, "tp": 4},
            realizations=(
                RealizationSpec("dp0", "data_parallel", ("dp",)),
                RealizationSpec("tp0", "tensor_parallel", ("tp",)),
            ),
            event=ResourceEvent.axis_loss("tp", 3, dp_index=0),
            backend_features=frozenset({"dtensor_tp_reshard", "shard_map_metadata"}),
            committed_checkpoint=True,
        ),
        ScenarioSpec(
            id="tp_rank_failure_optimizer_unavailable",
            description="Shape-valid TP reshard must be rejected when exact optimizer state has no source.",
            axes={"dp": 2, "tp": 4},
            realizations=(
                RealizationSpec("dp0", "data_parallel", ("dp",)),
                RealizationSpec("tp0", "tensor_parallel", ("tp",)),
            ),
            event=ResourceEvent.axis_loss("tp", 3, dp_index=0),
            backend_features=frozenset({"dtensor_tp_reshard", "shard_map_metadata"}),
            missing_sources=("optimizer",),
        ),
        ScenarioSpec(
            id="pp_stage_failure",
            description="PP repartition is planned but lowered to checkpoint restore in PyTorch v0.",
            axes={"dp": 2, "pp": 4},
            realizations=(
                RealizationSpec("dp0", "data_parallel", ("dp",)),
                RealizationSpec("pp0", "pipeline_parallel", ("pp",)),
            ),
            event=ResourceEvent.axis_loss("pp", 1, dp_index=0),
            committed_checkpoint=True,
        ),
        ScenarioSpec(
            id="cp_worker_failure",
            description="CP shrink is planned but lowered to checkpoint restore unless backend support appears.",
            axes={"dp": 2, "cp": 4},
            realizations=(
                RealizationSpec("dp0", "data_parallel", ("dp",)),
                RealizationSpec("cp0", "context_parallel", ("cp",)),
            ),
            event=ResourceEvent.axis_loss("cp", 1, dp_index=0),
            committed_checkpoint=True,
        ),
        ScenarioSpec(
            id="multiple_faults_same_replica",
            description="Batched faults in one replica should drop or restore once, not greedily twice.",
            axes={"dp": 2, "tp": 2},
            realizations=(
                RealizationSpec("dp0", "data_parallel", ("dp",)),
                RealizationSpec("tp0", "tensor_parallel", ("tp",)),
            ),
            event=ResourceEvent("loss:replica0:batched", "loss", ("0", "1")),
            committed_checkpoint=True,
        ),
        ScenarioSpec(
            id="join_spare_devices",
            description="Bundle admission holds fragmented joins until a full structural unit exists.",
            axes={"dp": 2},
            realizations=(RealizationSpec("dp0", "data_parallel", ("dp",)),),
            event=ResourceEvent("join:2", "join", "2"),
            policy_metadata={"admission": BundleAdmission(unit="replica", bundle_size=2)},
        ),
    )


def simulate_scenarios(
    scenarios: tuple[ScenarioSpec, ...] | list[ScenarioSpec] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scenario in scenarios or built_in_scenarios():
        policy = _policy_for(scenario)
        state = _state_for(scenario, policy)
        decision = recover(
            state,
            scenario.event,
            policy=policy,
            backend_features=set(scenario.backend_features),
        )
        rows.append(_result_for(scenario, state, decision))
    return rows


def write_artifacts(results: list[dict[str, Any]], out_dir: str | Path) -> dict[str, str]:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": root / "planner_scenarios.json",
        "plan_choices_csv": root / "plan_choices.csv",
        "state_rejections_csv": root / "state_availability_rejections.csv",
        "retained_capacity_csv": root / "retained_capacity.csv",
    }
    paths["json"].write_text(json.dumps({"scenarios": results}, indent=2, sort_keys=True))
    with paths["plan_choices_csv"].open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "scenario",
                "ok",
                "selected_action",
                "selected_id",
                "selected_score",
                "rejected_count",
            ],
        )
        writer.writeheader()
        for row in results:
            selected = row["selected"]
            writer.writerow(
                {
                    "scenario": row["id"],
                    "ok": row["ok"],
                    "selected_action": selected["action"],
                    "selected_id": selected["id"],
                    "selected_score": selected["cost"]["score"],
                    "rejected_count": len(row["rejected"]),
                }
            )
    with paths["state_rejections_csv"].open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["scenario", "candidate", "check", "reason", "region"])
        writer.writeheader()
        for row in results:
            for rejected in row["rejected"]:
                for item in rejected["certificate"]["items"]:
                    if item["ok"]:
                        continue
                    writer.writerow(
                        {
                            "scenario": row["id"],
                            "candidate": rejected["id"],
                            "check": item["name"],
                            "reason": item["reason"],
                            "region": item.get("evidence", {}).get("region", ""),
                        }
                    )
    with paths["retained_capacity_csv"].open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["scenario", "fluid_retained_capacity", "dp_drop_retained_capacity", "ideal_retained_capacity"],
        )
        writer.writeheader()
        for row in results:
            writer.writerow({"scenario": row["id"], **row["capacity"]})
    return {key: str(value) for key, value in paths.items()}


def scenario_from_files(layout_path: str | Path, events_path: str | Path) -> ScenarioSpec:
    layout = _load_structured(Path(layout_path))
    events = _load_structured(Path(events_path))
    axes = {str(k): int(v) for k, v in (layout.get("axes") or layout).items()}
    realizations = tuple(
        RealizationSpec(
            str(item.get("name", f"{item['kind']}0")),
            str(item["kind"]),
            tuple(str(axis) for axis in item.get("axes", ())),
        )
        for item in layout.get("realizations", [])
    ) or _default_realizations_for_axes(axes)
    event = _event_from_dict(events.get("event", events))
    return ScenarioSpec(
        id=str(layout.get("id", "custom")),
        description=str(layout.get("description", "custom planner scenario")),
        axes=axes,
        realizations=realizations,
        event=event,
        backend_features=frozenset(str(v) for v in layout.get("backend_features", ())),
        committed_checkpoint=bool(layout.get("committed_checkpoint", False)),
        spare_count=int(layout.get("spare_count", 0)),
        missing_sources=tuple(str(v) for v in layout.get("missing_sources", ())),
    )


def _policy_for(scenario: ScenarioSpec) -> RecoveryPolicy:
    metadata = dict(scenario.policy_metadata or {})
    admission = metadata.pop("admission", None)
    return RecoveryPolicy(
        allow=[
            Allow.RebalanceWork,
            Allow.BypassUnit,
            Allow.DropStructuralUnit,
            Allow.SwapSpare,
            Allow.AdmitUnit,
            Allow.Reshard,
            Allow.RestoreCheckpoint,
        ],
        admission=admission,
        min_axes={"dp": 2, **dict(scenario.min_axes or {})},
        valid_sizes={axis: set(range(1, size + 1)) for axis, size in scenario.axes.items()},
        **metadata,
    )


def _state_for(scenario: ScenarioSpec, policy: RecoveryPolicy) -> LayoutState:
    world_size = 1
    for size in scenario.axes.values():
        world_size *= int(size)
    state = simple_dp_state(world_size, policy=policy)
    mesh = MeshSpec("train").axes(**{axis: Axis(size, min_size=policy.min_axes.get(axis, 1), valid_sizes=set(range(1, size + 1))) for axis, size in scenario.axes.items()})
    devices = dict(state.devices)
    for idx in range(scenario.spare_count):
        rank = str(world_size + idx)
        devices[rank] = Device(
            id=rank,
            node_id="spare",
            type="mock",
            global_rank=world_size + idx,
            local_rank=world_size + idx,
            memory_bytes=16 * 1024**3,
            state=DeviceState.SPARE,
        )
    sources = state.sources
    if scenario.missing_sources:
        missing = tuple(scenario.missing_sources)
        sources = SourceTable(
            {
                region_id: value
                for region_id, value in state.sources.sources.items()
                if not any(str(region_id).startswith(prefix) or str(region_id) == prefix for prefix in missing)
            }
        )
    checkpoints = state.checkpoints
    if scenario.committed_checkpoint:
        checkpoints = CheckpointRegistry(
            (
                CheckpointRecord(
                    id=f"{scenario.id}-ckpt",
                    path=f"/tmp/fluidft/{scenario.id}/ckpt",
                    step=10,
                    epoch=state.epoch,
                    status=CheckpointStatus.COMMITTED,
                ),
            )
        )
        checkpoint_source = RecoverySource(
            kind="durable_checkpoint",
            ref=StorageRef(
                kind="remote_checkpoint",
                location=f"/tmp/fluidft/{scenario.id}/ckpt",
                checkpoint_id=f"{scenario.id}-ckpt",
            ),
            freshness_epoch=state.epoch,
            committed=True,
            cost=10.0,
        )
        sources = SourceTable(
            {
                region_id: [checkpoint_source, *sources.for_region(region_id)]
                for region_id in state.regions
            }
        )
    return replace(
        state,
        devices=devices,
        organization=Organization(meshes={"train": mesh}),
        realizations=scenario.realizations,
        sources=sources,
        checkpoints=checkpoints,
    )


def _result_for(scenario: ScenarioSpec, state: LayoutState, decision: Any) -> dict[str, Any]:
    selected = decision.plan.as_dict()
    original = max(1, len(state.mesh.device_ids))
    retained = len(decision.plan.target_state.active_devices) / original if decision.ok else 0.0
    failed = len([d for d in decision.plan.target_state.devices.values() if d.state is DeviceState.FAILED])
    capacity = {
        "fluid_retained_capacity": retained,
        "dp_drop_retained_capacity": _dp_drop_capacity(state, scenario.event),
        "ideal_retained_capacity": max(0.0, (original - max(1, failed)) / original),
    }
    return {
        "id": scenario.id,
        "description": scenario.description,
        "event": {
            "id": scenario.event.id,
            "kind": str(scenario.event.kind),
            "subjects": list(scenario.event.subjects),
            "payload": dict(scenario.event.payload),
        },
        "backend_features": sorted(scenario.backend_features),
        "ok": decision.ok,
        "selected": selected,
        "rejected": [plan.as_dict() for plan in decision.rejected],
        "candidate_count": len(decision.candidates),
        "capacity": capacity,
        "baselines": _baseline_verdicts(state, scenario.event),
    }


def _dp_drop_capacity(state: LayoutState, event: ResourceEvent) -> float:
    if "dp" not in state.mesh.axis_names:
        return 0.0
    dp_size = state.mesh.axis("dp").size
    if dp_size <= 1:
        return 0.0
    return (dp_size - 1) / dp_size


def _baseline_verdicts(state: LayoutState, event: ResourceEvent) -> dict[str, str]:
    axis = event.payload.get("axis")
    return {
        "checkpoint_restart": "supported_if_committed_checkpoint_exists",
        "torchft_drop": "supported_for_dp_replica_loss" if axis in {None, "dp"} else "unsupported_for_non_dp_axis",
        "ntp_reduced_tp": "modeled_candidate" if axis == "tp" else "not_applicable",
        "hetu_asymmetric_reshard": "modeled_candidate" if axis in {"tp", "pp", "cp", "ep"} else "not_applicable",
        "fixed_spare": "requires_compatible_spare_and_state_source",
    }


def _default_realizations_for_axes(axes: dict[str, int]) -> tuple[RealizationSpec, ...]:
    out = []
    for axis, kind in (
        ("dp", "data_parallel"),
        ("tp", "tensor_parallel"),
        ("pp", "pipeline_parallel"),
        ("cp", "context_parallel"),
        ("ep", "expert_parallel"),
    ):
        if axis in axes:
            out.append(RealizationSpec(f"{axis}0", kind, (axis,)))
    return tuple(out) or DEFAULT_REALIZATIONS


def _event_from_dict(data: dict[str, Any]) -> ResourceEvent:
    kind = str(data.get("kind", "loss"))
    if kind == "degrade":
        return ResourceEvent.degrade(str(data.get("rank", data.get("subject", "0"))), float(data.get("alpha", 1.0)))
    if kind == "axis_loss":
        return ResourceEvent.axis_loss(
            str(data["axis"]),
            int(data.get("axis_index", data.get("unit", 0))),
            dp_index=data.get("dp_index"),
        )
    if kind == "join":
        return ResourceEvent(str(data.get("id", f"join:{data.get('rank', '0')}")), "join", str(data.get("rank", data.get("subject", "0"))))
    return ResourceEvent.loss(str(data.get("rank", data.get("subject", "0"))))


def _load_structured(path: Path) -> dict[str, Any]:
    text = path.read_text()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        import yaml  # type: ignore

        return yaml.safe_load(text) or {}
    except Exception as exc:
        raise ValueError(f"{path} must be JSON, or YAML when PyYAML is installed") from exc


__all__ = [
    "ScenarioSpec",
    "built_in_scenarios",
    "scenario_from_files",
    "simulate_scenarios",
    "write_artifacts",
]
