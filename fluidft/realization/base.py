"""Parallelism realization plugins for Fluid-RLC."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Protocol

from fluidft.api.policy import AdmissionMode, RecoveryPolicy, RepairKind
from fluidft.core.state import (
    CheckpointStatus,
    DeviceState,
    LayoutState,
    MeshSpec,
    ResourceEvent,
)
from fluidft.ir.ops import OpKind, TransitionIROp


@dataclass(frozen=True)
class TargetLayout:
    id: str
    action: str
    state: LayoutState
    ops: tuple[TransitionIROp, ...]
    required_sources: tuple[str, ...] = ()
    required_backend_features: tuple[str, ...] = ()
    cost_terms: dict[str, float] = field(default_factory=dict)
    explanation: str = ""
    metadata: dict[str, object] = field(default_factory=dict)


class Realization(Protocol):
    name: str
    kind: str
    axes: tuple[str, ...]

    def propose(
        self,
        state: LayoutState,
        events: tuple[ResourceEvent, ...],
        policy: RecoveryPolicy,
    ) -> tuple[TargetLayout, ...]:
        ...


def _event_device_ids(events: tuple[ResourceEvent, ...], kind: str) -> tuple[str, ...]:
    ids: list[str] = []
    for event in events:
        if str(event.kind) == kind or str(event.kind).endswith(kind.upper()):
            ids.extend(event.subjects)
    return tuple(dict.fromkeys(ids))


def _events_of_kind(events: tuple[ResourceEvent, ...], kind: str) -> tuple[ResourceEvent, ...]:
    return tuple(
        event
        for event in events
        if str(event.kind) == kind or str(event.kind).endswith(kind.upper())
    )


def _failed_device_ids(state: LayoutState, events: tuple[ResourceEvent, ...]) -> tuple[str, ...]:
    ids = set(_event_device_ids(events, "loss"))
    node_ids = set(_event_device_ids(events, "node_loss"))
    for device_id, device in state.devices.items():
        if device.node_id in node_ids:
            ids.add(device_id)
    return tuple(sorted(ids))


def _active_survivors(state: LayoutState, failed: tuple[str, ...]) -> tuple[str, ...]:
    failed_set = set(failed)
    return tuple(
        device_id
        for device_id, device in state.devices.items()
        if device.active_like and device_id not in failed_set
    )


def _mesh_for_survivors(mesh: MeshSpec, axis_name: str, survivors: tuple[str, ...]) -> MeshSpec:
    axis = mesh.axis(axis_name)
    return mesh.with_axis_size(axis_name, len(survivors), tuple(survivors))


@dataclass(frozen=True)
class DataParallel:
    axis: str = "dp"
    name: str = "data_parallel"
    kind: str = "data_parallel"

    @property
    def axes(self) -> tuple[str, ...]:
        return (self.axis,)

    def propose(
        self,
        state: LayoutState,
        events: tuple[ResourceEvent, ...],
        policy: RecoveryPolicy,
    ) -> tuple[TargetLayout, ...]:
        damaged = state.mark_events(events)
        out: list[TargetLayout] = []
        out.extend(self._rebalance(damaged, events, policy))
        out.extend(self._bypass(damaged, events, policy))
        out.extend(self._drop_or_restore(damaged, events, policy))
        out.extend(self._swap(damaged, events, policy))
        out.extend(self._admit_or_hold(damaged, events, policy))
        return tuple(out)

    def _rebalance(
        self,
        state: LayoutState,
        events: tuple[ResourceEvent, ...],
        policy: RecoveryPolicy,
    ) -> list[TargetLayout]:
        if not policy.allows(RepairKind.REBALANCE_WORK):
            return []
        weights = {device_id: device.alpha for device_id, device in state.active_devices.items()}
        changed = False
        for event in events:
            if str(event.kind).endswith("DEGRADE") or str(event.kind) == "degrade":
                changed = True
                device_id = event.subjects[0]
                weights[device_id] = float(event.payload.get("alpha", 1.0))
        if not changed:
            return []
        total = sum(max(0.0, v) for v in weights.values())
        ops = (
            TransitionIROp(
                "install-weighted-ddp-hook",
                OpKind.INSTALL_DDP_HOOK,
                {"rank_weights": weights, "total_weight": total},
            ),
            TransitionIROp(
                "update-sampler-weights",
                OpKind.UPDATE_SAMPLER_WEIGHTS,
                {"rank_weights": weights, "total_weight": total},
            ),
            TransitionIROp("commit-epoch", OpKind.COMMIT_EPOCH, {"epoch": state.epoch + 1}),
        )
        return [
            TargetLayout(
                id="dp:rebalance_work",
                action=RepairKind.REBALANCE_WORK.value,
                state=replace(state, epoch=state.epoch + 1),
                ops=ops,
                cost_terms={"steady_state_slowdown": max(0.0, 1.0 - min(weights.values()))},
                explanation="same layout with weighted work assignment for degraded ranks",
                metadata={"rank_weights": weights},
            )
        ]

    def _bypass(
        self,
        state: LayoutState,
        events: tuple[ResourceEvent, ...],
        policy: RecoveryPolicy,
    ) -> list[TargetLayout]:
        if not policy.allows(RepairKind.BYPASS_UNIT):
            return []
        threshold = float(policy.metadata.get("bypass_alpha_threshold", 0.2))
        degraded = []
        for event in _events_of_kind(events, "degrade"):
            alpha = float(event.payload.get("alpha", 1.0))
            if alpha <= threshold:
                degraded.append((event.subjects[0], alpha))
        if not degraded:
            return []
        weights = {device_id: device.alpha for device_id, device in state.active_devices.items()}
        for device_id, _alpha in degraded:
            weights[device_id] = 0.0
        ops = (
            TransitionIROp(
                "install-bypass-ddp-hook",
                OpKind.INSTALL_DDP_HOOK,
                {"rank_weights": weights, "bypassed": [item[0] for item in degraded]},
            ),
            TransitionIROp(
                "update-bypass-sampler-weights",
                OpKind.UPDATE_SAMPLER_WEIGHTS,
                {"rank_weights": weights, "duration_steps": policy.metadata.get("bypass_duration_steps", 1)},
            ),
            TransitionIROp("commit-epoch", OpKind.COMMIT_EPOCH, {"epoch": state.epoch + 1}),
        )
        return [
            TargetLayout(
                id="dp:bypass_unit",
                action=RepairKind.BYPASS_UNIT.value,
                state=replace(state, epoch=state.epoch + 1),
                ops=ops,
                cost_terms={"steady_state_slowdown": 0.0, "lost_capacity": len(degraded) / max(1, len(state.active_devices))},
                explanation="temporarily assign zero work to severely degraded DP unit",
                metadata={"bypassed": tuple(device_id for device_id, _ in degraded), "rank_weights": weights},
            )
        ]

    def _drop_or_restore(
        self,
        state: LayoutState,
        events: tuple[ResourceEvent, ...],
        policy: RecoveryPolicy,
    ) -> list[TargetLayout]:
        failed = _failed_device_ids(state, events)
        if not failed:
            return []
        out: list[TargetLayout] = []
        survivors = _active_survivors(state, failed)
        min_size = policy.min_axes.get(self.axis, state.mesh.axis(self.axis).min_size)
        if (
            policy.allows(RepairKind.DROP_STRUCTURAL_UNIT)
            and len(survivors) >= max(1, min_size)
        ):
            mesh = _mesh_for_survivors(state.mesh, self.axis, survivors)
            organization = replace(state.organization, meshes={state.mesh.name: mesh})
            target = replace(
                state,
                organization=organization,
                epoch=state.epoch + 1,
            )
            ops = (
                TransitionIROp("quiesce-survivors", OpKind.QUIESCE, {"survivors": survivors}),
                TransitionIROp(
                    "rebuild-dp-group",
                    OpKind.REBUILD_GROUP,
                    {"members": [int(s) for s in survivors if str(s).isdigit()]},
                    destructive=True,
                ),
                TransitionIROp("rebind-regions", OpKind.REBIND_REGION, {"remove_owners": failed}),
                TransitionIROp("commit-epoch", OpKind.COMMIT_EPOCH, {"epoch": target.epoch}),
            )
            out.append(
                TargetLayout(
                    id="dp:drop_structural_unit",
                    action=RepairKind.DROP_STRUCTURAL_UNIT.value,
                    state=target,
                    ops=ops,
                    required_backend_features=("live_group_rebuild",),
                    cost_terms={
                        "rollback": 1.0,
                        "lost_capacity": len(failed) / max(1, len(state.devices)),
                        "recovery_time": 2.0,
                    },
                    explanation="remove failed DP structural unit and continue on survivors",
                    metadata={"failed": failed, "survivors": survivors},
                )
            )
        if policy.allows(RepairKind.RESTORE_CHECKPOINT):
            checkpoint = state.checkpoints.latest_committed()
            if checkpoint is not None:
                checkpoint_id = checkpoint.id
                checkpoint_path = checkpoint.path
                checkpoint_committed = True
            else:
                checkpoint_id = "latest_committed_checkpoint"
                checkpoint_path = "latest_committed_checkpoint"
                checkpoint_committed = False
            target = replace(state, epoch=state.epoch + 1)
            ops = (
                TransitionIROp("terminate-survivors", OpKind.EXIT_FOR_RESTART, {"survivors": survivors}),
                TransitionIROp(
                    "load-checkpoint",
                    OpKind.LOAD_CHECKPOINT,
                    {"checkpoint_id": checkpoint_id, "path": checkpoint_path},
                    destructive=True,
                ),
                TransitionIROp("commit-epoch", OpKind.COMMIT_EPOCH, {"epoch": target.epoch}),
            )
            out.append(
                TargetLayout(
                    id="dp:restore_checkpoint",
                    action=RepairKind.RESTORE_CHECKPOINT.value,
                    state=target,
                    ops=ops,
                    required_sources=("durable_checkpoint",),
                    cost_terms={"rollback": 5.0, "recovery_time": 30.0, "data_movement": 10.0},
                    explanation="restart target world from latest committed checkpoint",
                    metadata={
                        "checkpoint_id": checkpoint_id,
                        "checkpoint_committed": checkpoint_committed,
                    },
                )
            )
        return out

    def _admit_or_hold(
        self,
        state: LayoutState,
        events: tuple[ResourceEvent, ...],
        policy: RecoveryPolicy,
    ) -> list[TargetLayout]:
        joins = tuple(device_id for event in _events_of_kind(events, "join") for device_id in event.subjects)
        if not joins or not policy.allows(RepairKind.ADMIT_UNIT):
            return []
        active = tuple(state.mesh.device_ids)
        required = policy.admission.bundle_size or 1
        can_grow = policy.admission.mode in {AdmissionMode.ANY, AdmissionMode.BUNDLE} and len(joins) >= required
        if not can_grow:
            ops = (
                TransitionIROp("hold-joined-spares", OpKind.HOLD_SPARE, {"device_ids": joins}),
                TransitionIROp("commit-epoch", OpKind.COMMIT_EPOCH, {"epoch": state.epoch + 1}),
            )
            return [
                TargetLayout(
                    id="dp:hold_join_as_spare",
                    action=RepairKind.ADMIT_UNIT.value,
                    state=replace(state, epoch=state.epoch + 1, metadata={**state.metadata, "spares": joins}),
                    ops=ops,
                    cost_terms={"risk": 0.1},
                    explanation="joined devices do not form an admissible bundle, so they are held as spares",
                    metadata={"joined": joins, "admitted": (), "held_as_spare": joins},
                )
            ]
        admitted = joins[:required]
        new_devices = active + admitted
        mesh = state.mesh.with_axis_size(self.axis, len(new_devices), tuple(new_devices))
        organization = replace(state.organization, meshes={state.mesh.name: mesh})
        ops = (
            TransitionIROp("lease-joined-unit", OpKind.LEASE_DEVICES, {"device_ids": admitted}),
            TransitionIROp("admit-dp-unit", OpKind.ADMIT_UNIT, {"device_ids": admitted}),
            TransitionIROp("commit-epoch", OpKind.COMMIT_EPOCH, {"epoch": state.epoch + 1}),
        )
        return [
            TargetLayout(
                id="dp:admit_unit",
                action=RepairKind.ADMIT_UNIT.value,
                state=replace(state, organization=organization, epoch=state.epoch + 1),
                ops=ops,
                required_sources=("peer_replica", "durable_checkpoint"),
                required_backend_features=("live_group_rebuild", "state_copy"),
                cost_terms={"recovery_time": 5.0, "data_movement": 1.0},
                explanation="admit a joined bundle as a new DP unit",
                metadata={"joined": joins, "admitted": admitted, "held_as_spare": joins[required:]},
            )
        ]

    def _swap(
        self,
        state: LayoutState,
        events: tuple[ResourceEvent, ...],
        policy: RecoveryPolicy,
    ) -> list[TargetLayout]:
        if not policy.allows(RepairKind.SWAP_SPARE):
            return []
        failed = _failed_device_ids(state, events)
        spares = [device_id for device_id, device in state.devices.items() if device.state is DeviceState.SPARE]
        if not failed or not spares:
            return []
        spare = spares[0]
        ops = (
            TransitionIROp("lease-spare", OpKind.LEASE_DEVICES, {"device_id": spare}),
            TransitionIROp("copy-regions-to-spare", OpKind.COPY_REGION, {"source": "peer_or_checkpoint", "target": spare}),
            TransitionIROp("rebuild-group-with-spare", OpKind.REBUILD_GROUP, {"replace": {failed[0]: spare}}, destructive=True),
            TransitionIROp("commit-epoch", OpKind.COMMIT_EPOCH, {"epoch": state.epoch + 1}),
        )
        return [
            TargetLayout(
                id="dp:swap_spare",
                action=RepairKind.SWAP_SPARE.value,
                state=replace(state, epoch=state.epoch + 1),
                ops=ops,
                required_backend_features=("live_group_rebuild", "state_copy"),
                required_sources=("peer_replica", "durable_checkpoint"),
                cost_terms={"recovery_time": 8.0, "data_movement": 2.0, "risk": 1.0},
                explanation="replace failed device with compatible spare",
                metadata={"failed": failed[0], "spare": spare},
            )
        ]


@dataclass(frozen=True)
class PlanningOnlyRealization:
    name: str
    kind: str
    axes: tuple[str, ...]
    params: dict[str, object] = field(default_factory=dict)

    def propose(
        self,
        state: LayoutState,
        events: tuple[ResourceEvent, ...],
        policy: RecoveryPolicy,
    ) -> tuple[TargetLayout, ...]:
        if not policy.allows(RepairKind.RESHARD):
            return ()
        failed = _failed_device_ids(state, events)
        if not failed:
            return ()
        targets: list[TargetLayout] = []
        for axis_name in self.axes:
            if axis_name not in state.mesh.axis_names:
                continue
            axis = state.mesh.axis(axis_name)
            for size in axis.candidates_below():
                target = replace(state, epoch=state.epoch + 1)
                ops = (
                    TransitionIROp("wait-checkpoint", OpKind.WAIT_CHECKPOINT_COMMIT, {"required": True}),
                    TransitionIROp("load-checkpoint-target-layout", OpKind.LOAD_CHECKPOINT, {"axis": axis_name, "size": size}),
                    TransitionIROp("commit-epoch", OpKind.COMMIT_EPOCH, {"epoch": target.epoch}),
                )
                targets.append(
                    TargetLayout(
                        id=f"{self.kind}:reshard:{axis_name}:{size}",
                        action=RepairKind.RESHARD.value,
                        state=target,
                        ops=ops,
                        required_sources=("durable_checkpoint",),
                        cost_terms={
                            "rollback": 5.0,
                            "recovery_time": 45.0,
                            "data_movement": 20.0,
                            "heterogeneity": 1.0,
                        },
                        explanation=(
                            f"{self.kind} target-layout planning is real, "
                            "but v0.1 lowers this reshape to checkpoint restore"
                        ),
                        metadata={"axis": axis_name, "target_size": size, "planning_only": True},
                    )
                )
        return tuple(targets)


def default_realizations(state: LayoutState | None = None) -> tuple[Realization, ...]:
    realizations: list[Realization] = [DataParallel()]
    if state is not None:
        for spec in state.realizations:
            if spec.kind == "data_parallel":
                continue
            if spec.kind in {
                "tensor_parallel",
                "pipeline_parallel",
                "context_parallel",
                "expert_parallel",
                "fsdp",
            }:
                realizations.append(
                    PlanningOnlyRealization(spec.name, spec.kind, spec.axes, dict(spec.params))
                )
    return tuple(realizations)


def TensorParallel(axis: str = "tp", **params) -> PlanningOnlyRealization:
    return PlanningOnlyRealization("tp0", "tensor_parallel", (axis,), dict(params))


def PipelineParallel(axis: str = "pp", **params) -> PlanningOnlyRealization:
    return PlanningOnlyRealization("pp0", "pipeline_parallel", (axis,), dict(params))


def ContextParallel(axis: str = "cp", **params) -> PlanningOnlyRealization:
    return PlanningOnlyRealization("cp0", "context_parallel", (axis,), dict(params))


def ExpertParallel(axis: str = "ep", **params) -> PlanningOnlyRealization:
    return PlanningOnlyRealization("ep0", "expert_parallel", (axis,), dict(params))


__all__ = [
    "ContextParallel",
    "DataParallel",
    "ExpertParallel",
    "PipelineParallel",
    "PlanningOnlyRealization",
    "Realization",
    "TargetLayout",
    "TensorParallel",
    "default_realizations",
]
