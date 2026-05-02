"""Parallelism realization plugins for FluidFT."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Protocol

from fluidft.api.policy import AdmissionMode, RecoveryPolicy, RepairKind
from fluidft.core.state import (
    AxisSpec,
    CheckpointStatus,
    DeviceState,
    LayoutState,
    MeshSpec,
    Organization,
    ReplicaLayout,
    ResourceEvent,
    derive_uniform_replicas,
)
from fluidft.ir.ops import OpKind, TransitionIROp
from fluidft.planner import cost as _cost


def _estimated_state_bytes(state: LayoutState) -> int:
    """Total bytes of param + optimizer regions in a state. Used to feed
    the bandwidth-aware cost model. Falls back to a 1 GB default when the
    state's regions don't carry shape info (early planning, mock states)."""
    total = 0
    for region in state.regions.values():
        shape = getattr(region, "shape", None)
        dtype_bytes = getattr(region, "dtype_bytes", 4)
        if shape:
            n = 1
            for dim in shape:
                n *= int(dim)
            total += n * int(dtype_bytes)
    return total or 1_000_000_000  # 1 GB default for unsized regions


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
    ids: set[str] = set()
    for event in events:
        if str(event.kind) == "loss" or str(event.kind).endswith("LOSS"):
            if _axis_failure_spec(event) is None:
                ids.update(event.subjects)
        # A preempt with a still-future deadline is treated as failed for the
        # purpose of damage analysis. Realizations propose a proactive reshape
        # whose cost the certifier compares against ``effective_deadline_ms``.
        if str(event.kind) == "preempt" or str(event.kind).endswith("PREEMPT"):
            ids.update(event.subjects)
    node_ids = set(_event_device_ids(events, "node_loss"))
    for device_id, device in state.devices.items():
        if device.node_id in node_ids:
            ids.add(device_id)
    ids.update(_axis_failed_device_ids(state, events))
    return tuple(sorted(ids))


def _attach_preempt_deadline(candidate: TargetLayout, deadline_ms: float) -> TargetLayout:
    """Stamp ``preempt_deadline_ms`` into a candidate's metadata.

    Used by realizations whose damage-analysis path treated a preempt as a
    fault. The certifier reads this field via ``C_PREEMPT_DEADLINE`` and
    rejects candidates whose lower-bound recovery time would miss the
    deadline.
    """

    from dataclasses import replace as _replace

    metadata = dict(candidate.metadata)
    metadata["preempt_deadline_ms"] = float(deadline_ms)
    return _replace(candidate, metadata=metadata)


def _preempt_deadline_ms(events: tuple[ResourceEvent, ...]) -> float | None:
    """Tightest still-future preempt deadline across the event batch.

    Returns ``None`` if no preempt event carries an ``effective_deadline_ms``.
    Otherwise returns the smallest deadline (most-constrained reshape window).
    """

    deadlines: list[float] = []
    for event in events:
        if str(event.kind) == "preempt" or str(event.kind).endswith("PREEMPT"):
            value = event.payload.get("effective_deadline_ms")
            if value is not None:
                try:
                    deadlines.append(float(value))
                except (TypeError, ValueError):
                    continue
    if not deadlines:
        return None
    return min(deadlines)


def _active_survivors(state: LayoutState, failed: tuple[str, ...]) -> tuple[str, ...]:
    failed_set = set(failed)
    return tuple(
        device_id
        for device_id, device in state.devices.items()
        if device.active_like and device_id not in failed_set
    )


@dataclass(frozen=True)
class StructuralDrop:
    survivors: tuple[str, ...]
    dropped: tuple[str, ...]
    dropped_axis_values: tuple[int, ...]
    target_axis_size: int


def _mesh_coordinates(mesh: MeshSpec) -> dict[str, tuple[int, ...]]:
    coordinates: dict[str, tuple[int, ...]] = {}
    shape = mesh.shape
    for linear_index, device_id in enumerate(mesh.device_ids):
        remaining = linear_index
        reversed_coords: list[int] = []
        for size in reversed(shape):
            reversed_coords.append(remaining % size)
            remaining //= size
        coordinates[str(device_id)] = tuple(reversed(reversed_coords))
    return coordinates


def _axis_failed_device_ids(state: LayoutState, events: tuple[ResourceEvent, ...]) -> tuple[str, ...]:
    mesh = state.mesh
    coordinates = _mesh_coordinates(mesh)
    out: set[str] = set()
    for event in events:
        spec = _axis_failure_spec(event)
        if spec is None:
            continue
        axis_name, axis_value, dp_value = spec
        if axis_name not in mesh.axis_names:
            continue
        axis_index = mesh.axis_names.index(axis_name)
        dp_index = mesh.axis_names.index("dp") if "dp" in mesh.axis_names else None
        for device_id, coord in coordinates.items():
            if coord[axis_index] != axis_value:
                continue
            if dp_value is not None and dp_index is not None and coord[dp_index] != dp_value:
                continue
            out.add(device_id)
    return tuple(sorted(out))


def _axis_failure_spec(event: ResourceEvent) -> tuple[str, int, int | None] | None:
    kind = str(event.kind)
    payload = event.payload
    axis = payload.get("axis") or payload.get("failed_axis")
    if axis is None and kind in {"axis_loss", "EventKind.AXIS_LOSS"}:
        axis = payload.get("name")
    if axis is None:
        return None
    value = (
        payload.get("axis_index")
        if payload.get("axis_index") is not None
        else payload.get("axis_value", payload.get("unit_index", payload.get("unit")))
    )
    if value is None:
        value = event.subjects[0]
    dp_value = payload.get("dp_index", payload.get("dp_value", payload.get("replica")))
    return str(axis), int(value), int(dp_value) if dp_value is not None else None


def _dp_axis_values_to_drop(
    state: LayoutState,
    dp_axis: str,
    failed: tuple[str, ...],
    events: tuple[ResourceEvent, ...],
) -> tuple[tuple[int, ...], tuple[dict[str, int | str | None], ...]]:
    mesh = state.mesh
    coordinates = _mesh_coordinates(mesh)
    dp_index = mesh.axis_names.index(dp_axis)
    values: set[int] = {
        coordinates[device_id][dp_index]
        for device_id in failed
        if device_id in coordinates
    }
    specs: list[dict[str, int | str | None]] = []
    for event in events:
        spec = _axis_failure_spec(event)
        if spec is None:
            continue
        axis_name, axis_value, explicit_dp_value = spec
        if axis_name not in mesh.axis_names:
            continue
        axis_index = mesh.axis_names.index(axis_name)
        if axis_name == dp_axis:
            values.add(axis_value)
        elif explicit_dp_value is not None:
            values.add(explicit_dp_value)
        else:
            values.update(
                coord[dp_index]
                for coord in coordinates.values()
                if coord[axis_index] == axis_value
            )
        specs.append({"axis": axis_name, "axis_index": axis_value, "dp_index": explicit_dp_value})
    return tuple(sorted(values)), tuple(specs)


def _structural_drop_for_axis(
    state: LayoutState,
    axis_name: str,
    failed: tuple[str, ...],
    events: tuple[ResourceEvent, ...] = (),
) -> StructuralDrop:
    mesh = state.mesh
    axis_index = mesh.axis_names.index(axis_name)
    coordinates = _mesh_coordinates(mesh)
    failed_axis_values, _specs = _dp_axis_values_to_drop(state, axis_name, failed, events)
    if not failed_axis_values:
        failed_axis_values = {
            coordinates[device_id][axis_index]
            for device_id in mesh.device_ids[:1]
            if device_id in coordinates
        }
    dropped = tuple(
        device_id
        for device_id in mesh.device_ids
        if coordinates[str(device_id)][axis_index] in failed_axis_values
    )
    dropped_set = set(dropped)
    survivors = tuple(
        str(device_id)
        for device_id in mesh.device_ids
        if str(device_id) not in dropped_set
        and state.devices.get(str(device_id)) is not None
        and state.devices[str(device_id)].active_like
    )
    return StructuralDrop(
        survivors=survivors,
        dropped=tuple(str(device_id) for device_id in dropped),
        dropped_axis_values=tuple(sorted(failed_axis_values)),
        target_axis_size=mesh.axis(axis_name).size - len(failed_axis_values),
    )


def _mesh_after_structural_drop(mesh: MeshSpec, axis_name: str, drop: StructuralDrop) -> MeshSpec:
    return mesh.with_axis_size(axis_name, drop.target_axis_size, drop.survivors)


def _mark_dropped_devices(
    state: LayoutState,
    dropped: tuple[str, ...],
    failed: tuple[str, ...],
) -> dict[str, object]:
    failed_set = set(failed)
    dropped_set = set(dropped)
    devices = dict(state.devices)
    for device_id in dropped_set:
        device = devices.get(device_id)
        if device is None:
            continue
        devices[device_id] = replace(
            device,
            state=DeviceState.FAILED if device_id in failed_set else DeviceState.DRAINING,
            degraded=None,
        )
    return devices


@dataclass(frozen=True)
class DataParallel:
    axis: str = "dp"
    name: str = "data_parallel"
    kind: str = "data_parallel"
    params: dict[str, object] = field(default_factory=dict)

    @property
    def axes(self) -> tuple[str, ...]:
        return (self.axis,)

    def propose(
        self,
        state: LayoutState,
        events: tuple[ResourceEvent, ...],
        policy: RecoveryPolicy,
    ) -> tuple[TargetLayout, ...]:
        if self.axis not in state.mesh.axis_names:
            return ()
        damaged = state.mark_events(events)
        out: list[TargetLayout] = []
        out.extend(self._rebalance(damaged, events, policy))
        out.extend(self._bypass(damaged, events, policy))
        out.extend(self._drop_or_restore(damaged, events, policy))
        out.extend(self._swap(damaged, events, policy))
        out.extend(self._admit_or_hold(damaged, events, policy))
        deadline_ms = _preempt_deadline_ms(events)
        if deadline_ms is not None:
            out = [_attach_preempt_deadline(c, deadline_ms) for c in out]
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
                cost_terms=_cost.estimate_rebalance(min_weight=min(weights.values())),
                explanation="same layout with weighted work assignment for degraded ranks",
                metadata={"rank_weights": weights, "scope": "cohort"},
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
                cost_terms=_cost.estimate_bypass(
                    degraded_count=len(degraded),
                    active_count=len(state.active_devices),
                ),
                explanation="temporarily assign zero work to severely degraded DP unit",
                metadata={
                    "bypassed": tuple(device_id for device_id, _ in degraded),
                    "rank_weights": weights,
                    "scope": "cohort",
                },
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
        structural_drop = _structural_drop_for_axis(state, self.axis, failed, events)
        _axis_values, axis_failure_specs = _dp_axis_values_to_drop(state, self.axis, failed, events)
        survivors = structural_drop.survivors
        min_size = policy.min_axes.get(self.axis, state.mesh.axis(self.axis).min_size)
        if (
            policy.allows(RepairKind.DROP_STRUCTURAL_UNIT)
            and structural_drop.target_axis_size >= max(1, min_size)
            and len(survivors) > 0
        ):
            mesh = _mesh_after_structural_drop(state.mesh, self.axis, structural_drop)
            organization = replace(state.organization, meshes={state.mesh.name: mesh})
            target = replace(
                state,
                devices=_mark_dropped_devices(state, structural_drop.dropped, failed),
                organization=organization,
                epoch=state.epoch + 1,
            )
            prior_members = [int(s) for s in state.mesh.device_ids if str(s).isdigit()]
            new_members = [int(s) for s in survivors if str(s).isdigit()]
            rebuild_inverse = TransitionIROp(
                "rebuild-dp-group:inverse",
                OpKind.REBUILD_GROUP,
                {
                    "members": prior_members,
                    "group_specs": [
                        {
                            "id": f"dp:{state.epoch}:0",
                            "members": prior_members,
                            "backend": "nccl",
                            "purpose": "data_parallel",
                            "epoch": state.epoch,
                            "creation_order": 0,
                        }
                    ],
                },
                destructive=True,
            )
            ops = (
                TransitionIROp("quiesce-survivors", OpKind.QUIESCE, {"survivors": survivors}),
                TransitionIROp(
                    "rebuild-dp-group",
                    OpKind.REBUILD_GROUP,
                    {
                        "members": new_members,
                        "group_specs": [
                            {
                                "id": f"dp:{target.epoch}:0",
                                "members": new_members,
                                "backend": "nccl",
                                "purpose": "data_parallel",
                                "epoch": target.epoch,
                                "creation_order": 0,
                            }
                        ],
                    },
                    destructive=True,
                    compensating_op=rebuild_inverse,
                ),
                TransitionIROp(
                    "rebind-regions",
                    OpKind.REBIND_REGION,
                    {"remove_owners": structural_drop.dropped},
                    compensating_op=TransitionIROp(
                        "rebind-regions:inverse",
                        OpKind.REBIND_REGION,
                        {"restore_owners": structural_drop.dropped},
                    ),
                ),
                TransitionIROp("commit-epoch", OpKind.COMMIT_EPOCH, {"epoch": target.epoch}),
            )
            out.append(
                TargetLayout(
                    id="dp:drop_structural_unit",
                    action=RepairKind.DROP_STRUCTURAL_UNIT.value,
                    state=target,
                    ops=ops,
                    required_backend_features=("live_group_rebuild",),
                    cost_terms=_cost.estimate_drop_unit(
                        bytes_to_rebuild=_estimated_state_bytes(state),
                        failed_count=len(structural_drop.dropped),
                        total_count=len(state.mesh.device_ids),
                    ),
                    explanation=(
                        "remove the full DP structural unit containing the failed device "
                        "and continue on surviving DP replicas"
                    ),
                    metadata={
                        "failed": failed,
                        "dropped": structural_drop.dropped,
                        "dropped_axis": self.axis,
                        "dropped_axis_values": structural_drop.dropped_axis_values,
                        "axis_failures": axis_failure_specs,
                        "survivors": survivors,
                        "scope": "local",
                    },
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
                    cost_terms=_cost.estimate_checkpoint_restore(
                        bytes_to_restore=_estimated_state_bytes(state),
                    ),
                    explanation="restart target world from latest committed checkpoint",
                    metadata={
                        "checkpoint_id": checkpoint_id,
                        "checkpoint_committed": checkpoint_committed,
                        "scope": "cohort",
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
                    cost_terms=_cost.estimate_hold_spare(),
                    explanation="joined devices do not form an admissible bundle, so they are held as spares",
                    metadata={"joined": joins, "admitted": (), "held_as_spare": joins, "scope": "local"},
                )
            ]
        admitted = joins[:required]
        new_devices = active + admitted
        mesh = state.mesh.with_axis_size(self.axis, len(new_devices), tuple(new_devices))
        organization = replace(state.organization, meshes={state.mesh.name: mesh})
        ops = (
            TransitionIROp(
                "lease-joined-unit",
                OpKind.LEASE_DEVICES,
                {"device_ids": admitted},
                compensating_op=TransitionIROp(
                    "lease-joined-unit:inverse",
                    OpKind.HOLD_SPARE,
                    {"device_ids": list(admitted)},
                ),
            ),
            TransitionIROp(
                "admit-dp-unit",
                OpKind.ADMIT_UNIT,
                {"device_ids": admitted},
                compensating_op=TransitionIROp(
                    "admit-dp-unit:inverse",
                    OpKind.HOLD_SPARE,
                    {"device_ids": list(admitted)},
                ),
            ),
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
                cost_terms=_cost.estimate_admit_unit(
                    bytes_to_warmup=_estimated_state_bytes(state) // max(len(active), 1),
                ),
                explanation="admit a joined bundle as a new DP unit",
                metadata={
                    "joined": joins,
                    "admitted": admitted,
                    "held_as_spare": joins[required:],
                    "scope": "local",
                },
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
            TransitionIROp(
                "lease-spare",
                OpKind.LEASE_DEVICES,
                {"device_id": spare},
                compensating_op=TransitionIROp(
                    "lease-spare:inverse",
                    OpKind.HOLD_SPARE,
                    {"device_ids": [spare]},
                ),
            ),
            TransitionIROp("copy-regions-to-spare", OpKind.COPY_REGION, {"source": "peer_or_checkpoint", "target": spare}),
            TransitionIROp(
                "rebuild-group-with-spare",
                OpKind.REBUILD_GROUP,
                {"replace": {failed[0]: spare}},
                destructive=True,
                compensating_op=TransitionIROp(
                    "rebuild-group-with-spare:inverse",
                    OpKind.REBUILD_GROUP,
                    {"replace": {spare: failed[0]}},
                    destructive=True,
                ),
            ),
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
                cost_terms=_cost.estimate_swap_spare(
                    bytes_to_rebuild=_estimated_state_bytes(state) // max(len(state.mesh.device_ids), 1),
                ),
                explanation="replace failed device with compatible spare",
                metadata={"failed": failed[0], "spare": spare, "scope": "local"},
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
                        cost_terms=_cost.estimate_repartition_planning_only(
                            bytes_to_restore=_estimated_state_bytes(state),
                        ),
                        explanation=(
                            f"{self.kind} target-layout planning is real, "
                            "but v0.1 lowers this reshape to checkpoint restore"
                        ),
                        metadata={
                            "axis": axis_name,
                            "target_size": size,
                            "planning_only": True,
                            "scope": "cohort",
                        },
                    )
                )
        return tuple(targets)


@dataclass(frozen=True)
class TensorParallelRealization:
    axis: str = "tp"
    name: str = "tp0"
    kind: str = "tensor_parallel"
    params: dict[str, object] = field(default_factory=dict)

    @property
    def axes(self) -> tuple[str, ...]:
        return (self.axis,)

    def propose(
        self,
        state: LayoutState,
        events: tuple[ResourceEvent, ...],
        policy: RecoveryPolicy,
    ) -> tuple[TargetLayout, ...]:
        if not policy.allows(RepairKind.RESHARD):
            return ()
        failed = _failed_device_ids(state, events)
        if not failed or self.axis not in state.mesh.axis_names:
            return ()

        deadline_ms = _preempt_deadline_ms(events)

        def _finalise(targets: tuple[TargetLayout, ...]) -> tuple[TargetLayout, ...]:
            if deadline_ms is None:
                return targets
            return tuple(_attach_preempt_deadline(c, deadline_ms) for c in targets)

        # Live peer-assisted candidates (`liverecovery.md` Cases A and B).
        out: list[TargetLayout] = []
        out.extend(self._tp_same_shape_swap(state, failed, events, policy))
        out.extend(self._tp_reduced_shape_repair(state, failed, events, policy))

        axis = state.mesh.axis(self.axis)
        if not axis.candidates_below():
            return _finalise(tuple(out)) if out else ()

        drop = _structural_drop_for_axis(state, self.axis, failed, events)
        min_size = policy.min_axes.get(self.axis, axis.min_size)
        valid_targets = tuple(size for size in axis.candidates_below() if size <= drop.target_axis_size)
        if not valid_targets:
            return _finalise(tuple(out) + self._checkpoint_lowered(state, axis, policy))
        target_axis_size = max(size for size in valid_targets if size >= max(1, min_size))
        drop = _structural_shrink_to_axis_size(state, self.axis, failed, events, target_axis_size)
        if drop.target_axis_size < max(1, min_size) or not drop.survivors:
            return _finalise(tuple(out)) if out else ()

        mesh = _mesh_after_structural_drop(state.mesh, self.axis, drop)
        target = replace(
            state,
            devices=_mark_dropped_devices(state, drop.dropped, failed),
            organization=Organization(meshes={state.mesh.name: mesh}),
            epoch=state.epoch + 1,
        )
        from fluidft.backend.pytorch.dtensor_tp import attach_current_shard_map, plan_tp_reshard

        target = attach_current_shard_map(target, axis_name=self.axis)
        failed_ranks = {int(device_id) for device_id in failed if str(device_id).isdigit()}
        transfer_plan = plan_tp_reshard(
            state,
            target,
            axis_name=self.axis,
            failed_ranks=failed_ranks,
        )
        axis_types = tuple(target.metadata.get("mesh_axis_types", ())) or _mesh_axis_types(target)
        groups = _tp_group_specs(target.mesh, epoch=target.epoch, transport=str(policy.metadata.get("recovery_transport", "auto")))
        ops = (
            TransitionIROp("quiesce-tp-reshard", OpKind.QUIESCE, {"survivors": drop.survivors}),
            TransitionIROp(
                "rebuild-tp-groups",
                OpKind.REBUILD_GROUP,
                {"epoch": target.epoch, "group_specs": groups},
                destructive=True,
            ),
            TransitionIROp(
                "build-target-device-mesh",
                OpKind.BUILD_DEVICE_MESH,
                {
                    "mesh_shape": target.mesh.shape,
                    "mesh_dim_names": target.mesh.axis_names,
                    "mesh_dim_types": axis_types,
                },
            ),
            TransitionIROp(
                "reshard-dtensor-live",
                OpKind.RESHARD_DTENSOR,
                {
                    "axis": self.axis,
                    "transfer_plan": transfer_plan.as_dict(),
                    "publisher_global_rank": int(drop.survivors[0]) if str(drop.survivors[0]).isdigit() else 0,
                },
            ),
            TransitionIROp("validate-shard-map", OpKind.VALIDATE_SHARD_MAP, {}),
            TransitionIROp("commit-epoch", OpKind.COMMIT_EPOCH, {"epoch": target.epoch}),
        )
        out.append(
            TargetLayout(
                id=f"tensor_parallel:reshard:{self.axis}:{drop.target_axis_size}",
                action=RepairKind.RESHARD.value,
                state=target,
                ops=ops,
                required_sources=("live_owner",),
                required_backend_features=("dtensor_tp_reshard", "shard_map_metadata"),
                cost_terms={
                    **_cost.estimate_tp_reshard_live(
                        bytes_to_move=sum(t.target.byte_size_estimate for t in transfer_plan.transfers),
                        failed_count=len(drop.dropped),
                        total_count=len(state.mesh.device_ids),
                        same_shape=False,  # live reshard with shape change
                    ),
                    # Override rollback to 5.0 if a checkpoint fallback is required
                    # for any shard (transfer plan can't proceed live-only).
                    "rollback": _cost.ROLLBACK_FULL if transfer_plan.fallback_required else _cost.ROLLBACK_NONE,
                },
                explanation="live DTensor tensor-parallel reshard using shard-map transfer metadata",
                metadata={
                    "axis": self.axis,
                    "target_size": drop.target_axis_size,
                    "planning_only": False,
                    "failed": failed,
                    "dropped": drop.dropped,
                    "dropped_axis_values": drop.dropped_axis_values,
                    "survivors": drop.survivors,
                    "transfer_plan": transfer_plan.as_dict(),
                    "recovery_transport": str(policy.metadata.get("recovery_transport", "auto")),
                    "impossible_live_reason": "checkpoint fallback required for one or more shards"
                    if transfer_plan.fallback_required
                    else None,
                    "scope": "cohort",
                },
            )
        )
        out.extend(self._checkpoint_lowered(state, axis, policy))
        return _finalise(tuple(out))

    def _tp_same_shape_swap(
        self,
        state: LayoutState,
        failed: tuple[str, ...],
        events: tuple[ResourceEvent, ...],
        policy: RecoveryPolicy,
    ) -> list[TargetLayout]:
        """Case A — copy missing shard from healthy DP peer onto a leased spare."""

        if "dp" not in state.mesh.axis_names or self.axis not in state.mesh.axis_names:
            return []
        spares = [
            int(device_id)
            for device_id, device in state.devices.items()
            if device.state is DeviceState.SPARE and str(device_id).isdigit()
        ]
        if not spares:
            return []
        replicas = state.replicas
        damage = _classify_tp_damage(state, replicas, failed)
        if damage is None:
            return []
        damaged, peer, failed_indices = damage
        if len(failed_indices) > len(spares):
            return []

        replacements: dict[int, int] = {}
        used_spares: list[int] = []
        for idx in failed_indices:
            if idx >= len(damaged.ranks):
                return []
            failed_rank = int(damaged.ranks[idx])
            spare = spares[len(used_spares)]
            replacements[failed_rank] = int(spare)
            used_spares.append(int(spare))

        new_ranks = tuple(replacements.get(int(r), int(r)) for r in damaged.ranks)
        new_replica = ReplicaLayout(
            replica_id=damaged.replica_id,
            tp_degree=damaged.tp_degree,
            ranks=new_ranks,
            tp_group_id=f"tp:{state.epoch + 1}:{damaged.replica_id}",
            status="active",
            work_weight=damaged.work_weight,
        )
        new_replicas = {**replicas, damaged.replica_id: new_replica}
        organization = replace(state.organization, replicas=new_replicas)
        target = replace(state, organization=organization, epoch=state.epoch + 1)

        ops: list[TransitionIROp] = [
            TransitionIROp("lease-spare", OpKind.LEASE_SPARE, {"spare_ranks": used_spares}),
        ]
        for failed_idx, spare_rank in zip(failed_indices, used_spares, strict=False):
            peer_rank = int(peer.ranks[failed_idx]) if failed_idx < len(peer.ranks) else None
            if peer_rank is None:
                return []
            ops.append(
                TransitionIROp(
                    f"copy-shard-from-peer:{spare_rank}:from:{peer_rank}",
                    OpKind.COPY_SHARD_FROM_PEER,
                    {
                        "src_rank": peer_rank,
                        "dst_rank": int(spare_rank),
                        "tp_index": int(failed_idx),
                        "replica_id": damaged.replica_id,
                        "include_optimizer": True,
                    },
                )
            )
        replica_specs = _per_replica_tp_group_specs(
            replicas=new_replicas,
            epoch=target.epoch,
            transport=str(policy.metadata.get("recovery_transport", "auto")),
        )
        ops.append(
            TransitionIROp(
                "build-per-replica-tp-groups",
                OpKind.BUILD_PER_REPLICA_TP_GROUP,
                {"epoch": target.epoch, "group_specs": replica_specs},
                destructive=True,
            )
        )
        ops.append(
            TransitionIROp(
                "rebind-replaced-rank",
                OpKind.REBIND_REGION,
                {"replace_ranks": replacements},
            )
        )
        ops.append(TransitionIROp("validate-shard-map", OpKind.VALIDATE_SHARD_MAP, {}))
        ops.append(TransitionIROp("commit-epoch", OpKind.COMMIT_EPOCH, {"epoch": target.epoch}))

        return [
            TargetLayout(
                id=f"tensor_parallel:same_shape_swap:{damaged.replica_id}",
                action="tp_same_shape_swap",
                state=target,
                ops=tuple(ops),
                required_sources=("peer_replica",),
                required_backend_features=("peer_shard_transfer", "heterogeneous_tp"),
                cost_terms=_cost.estimate_tp_reshard_live(
                    bytes_to_move=(
                        len(failed_indices) * _estimated_state_bytes(state)
                        // max(len(state.mesh.device_ids), 1)
                    ),
                    failed_count=len(failed_indices),
                    total_count=len(state.mesh.device_ids),
                    same_shape=True,  # Case A: spare-assisted, no module rebuild
                ),
                explanation=(
                    f"replace {len(failed_indices)} failed TP rank(s) of {damaged.replica_id} "
                    f"with leased spare(s); copy shards from healthy DP peer {peer.replica_id}"
                ),
                metadata={
                    "damaged_replica": damaged.replica_id,
                    "peer_replica": peer.replica_id,
                    "failed_tp_indices": list(failed_indices),
                    "replacements": replacements,
                    "spares_leased": used_spares,
                    "scope": "local",
                },
            )
        ]

    def _tp_reduced_shape_repair(
        self,
        state: LayoutState,
        failed: tuple[str, ...],
        events: tuple[ResourceEvent, ...],
        policy: RecoveryPolicy,
    ) -> list[TargetLayout]:
        """Case B — damaged replica reshapes to a smaller TP degree using DP-peer slices."""

        if "dp" not in state.mesh.axis_names or self.axis not in state.mesh.axis_names:
            return []
        replicas = state.replicas
        damage = _classify_tp_damage(state, replicas, failed)
        if damage is None:
            return []
        damaged, peer, failed_indices = damage

        survivors_in_replica = [
            int(idx)
            for idx in range(damaged.tp_degree)
            if idx not in failed_indices
        ]
        if not survivors_in_replica:
            return []

        valid_smaller = [
            k for k in range(1, damaged.tp_degree)
            if all(_axis_divisible(region.shape, k) for region in state.regions.values())
            and k <= len(survivors_in_replica)
        ]
        if not valid_smaller:
            return []
        new_tp = max(valid_smaller)

        new_ranks = tuple(int(damaged.ranks[i]) for i in survivors_in_replica[:new_tp])
        new_replica = ReplicaLayout(
            replica_id=damaged.replica_id,
            tp_degree=new_tp,
            ranks=new_ranks,
            tp_group_id=f"tp:{state.epoch + 1}:{damaged.replica_id}",
            status="active",
            work_weight=float(new_tp) / float(damaged.tp_degree),
        )
        new_replicas = {**replicas, damaged.replica_id: new_replica}
        organization = replace(state.organization, replicas=new_replicas)
        target = replace(state, organization=organization, epoch=state.epoch + 1)

        replica_specs = _per_replica_tp_group_specs(
            replicas=new_replicas,
            epoch=target.epoch,
            transport=str(policy.metadata.get("recovery_transport", "auto")),
        )
        weights = {layout.replica_id: float(layout.tp_degree) for layout in new_replicas.values()}

        ops = (
            TransitionIROp("quiesce-tp-reshard", OpKind.QUIESCE, {"replica_id": damaged.replica_id}),
            TransitionIROp(
                "build-per-replica-tp-groups",
                OpKind.BUILD_PER_REPLICA_TP_GROUP,
                {"epoch": target.epoch, "group_specs": replica_specs},
                destructive=True,
            ),
            TransitionIROp(
                "rebuild-local-modules",
                OpKind.REBUILD_LOCAL_MODULES,
                {
                    "replica_id": damaged.replica_id,
                    "old_tp_degree": damaged.tp_degree,
                    "new_tp_degree": new_tp,
                    "ranks": new_ranks,
                    "failed_tp_indices": list(failed_indices),
                    "peer_ranks": list(peer.ranks),
                },
            ),
            TransitionIROp(
                "copy-slices-from-peer",
                OpKind.COPY_SHARD_FROM_PEER,
                {
                    "mode": "reshard_slices",
                    "replica_id": damaged.replica_id,
                    "old_tp_degree": damaged.tp_degree,
                    "new_tp_degree": new_tp,
                    "failed_tp_indices": list(failed_indices),
                    "old_ranks": list(damaged.ranks),
                    "new_ranks": list(new_ranks),
                    "peer_ranks": list(peer.ranks),
                    "include_optimizer": True,
                },
            ),
            TransitionIROp(
                "install-logical-reducer",
                OpKind.INSTALL_LOGICAL_REDUCER,
                {"enabled": True, "weights": weights},
            ),
            TransitionIROp("validate-shard-map", OpKind.VALIDATE_SHARD_MAP, {}),
            TransitionIROp("commit-epoch", OpKind.COMMIT_EPOCH, {"epoch": target.epoch}),
        )
        retained = (peer.tp_degree + new_tp) / (peer.tp_degree + damaged.tp_degree)
        return [
            TargetLayout(
                id=f"tensor_parallel:reduced_shape_repair:{damaged.replica_id}:{new_tp}",
                action="tp_reduced_shape_repair",
                state=target,
                ops=ops,
                required_sources=("peer_replica", "live_owner"),
                required_backend_features=(
                    "peer_shard_transfer",
                    "heterogeneous_tp",
                    "logical_reducer",
                ),
                cost_terms={
                    **_cost.estimate_tp_reshard_live(
                        bytes_to_move=(
                            2 * len(failed_indices) * _estimated_state_bytes(state)
                            // max(len(state.mesh.device_ids), 1)
                        ),
                        failed_count=len(failed_indices),
                        total_count=len(state.mesh.device_ids),
                        same_shape=False,  # Case B: shape change, module rebuild
                    ),
                    # Reduced-shape leaves the replica at lower TP degree until
                    # full rebuild — track the retained fraction explicitly.
                    "lost_capacity": 1.0 - retained,
                },
                explanation=(
                    f"reshape {damaged.replica_id} from TP={damaged.tp_degree} to TP={new_tp} "
                    f"using DP peer {peer.replica_id} for failed-shard slices; install logical "
                    "interval reducer for heterogeneous DP gradient sync"
                ),
                metadata={
                    "damaged_replica": damaged.replica_id,
                    "peer_replica": peer.replica_id,
                    "old_tp_degree": damaged.tp_degree,
                    "new_tp_degree": new_tp,
                    "failed_tp_indices": list(failed_indices),
                    "ranks": list(new_ranks),
                    "peer_ranks": list(peer.ranks),
                    "retained_capacity": retained,
                    "heterogeneous": True,
                    "scope": "scoped",
                },
            )
        ]

    def _checkpoint_lowered(
        self,
        state: LayoutState,
        axis: object,
        policy: RecoveryPolicy,
    ) -> tuple[TargetLayout, ...]:
        targets: list[TargetLayout] = []
        for size in getattr(axis, "candidates_below")():
            target = replace(state, epoch=state.epoch + 1)
            ops = (
                TransitionIROp("wait-checkpoint", OpKind.WAIT_CHECKPOINT_COMMIT, {"required": True}),
                TransitionIROp("load-checkpoint-target-layout", OpKind.LOAD_CHECKPOINT, {"axis": self.axis, "size": size}),
                TransitionIROp("commit-epoch", OpKind.COMMIT_EPOCH, {"epoch": target.epoch}),
            )
            targets.append(
                TargetLayout(
                    id=f"{self.kind}:reshard:{self.axis}:{size}",
                    action=RepairKind.RESHARD.value,
                    state=target,
                    ops=ops,
                    required_sources=("durable_checkpoint",),
                    cost_terms=_cost.estimate_repartition_planning_only(
                        bytes_to_restore=_estimated_state_bytes(state),
                    ),
                    explanation="tensor_parallel checkpoint fallback target for runtimes without live DTensor support",
                    metadata={
                        "axis": self.axis,
                        "target_size": size,
                        "planning_only": True,
                        "scope": "cohort",
                    },
                )
            )
        return tuple(targets)


def _structural_shrink_to_axis_size(
    state: LayoutState,
    axis_name: str,
    failed: tuple[str, ...],
    events: tuple[ResourceEvent, ...],
    target_axis_size: int,
) -> StructuralDrop:
    mesh = state.mesh
    axis_index = mesh.axis_names.index(axis_name)
    coordinates = _mesh_coordinates(mesh)
    failed_values, _specs = _dp_axis_values_to_drop(state, axis_name, failed, events)
    keep_values: list[int] = []
    for value in range(mesh.axis(axis_name).size):
        if value in failed_values:
            continue
        keep_values.append(value)
        if len(keep_values) == target_axis_size:
            break
    keep = set(keep_values)
    dropped = tuple(
        str(device_id)
        for device_id in mesh.device_ids
        if coordinates[str(device_id)][axis_index] not in keep
    )
    dropped_set = set(dropped)
    survivors = tuple(
        str(device_id)
        for device_id in mesh.device_ids
        if str(device_id) not in dropped_set
        and state.devices.get(str(device_id)) is not None
        and state.devices[str(device_id)].active_like
    )
    return StructuralDrop(
        survivors=survivors,
        dropped=dropped,
        dropped_axis_values=tuple(sorted(set(range(mesh.axis(axis_name).size)) - keep)),
        target_axis_size=int(target_axis_size),
    )


def _classify_tp_damage(
    state: LayoutState,
    replicas: dict[str, ReplicaLayout],
    failed: tuple[str, ...],
) -> tuple[ReplicaLayout, ReplicaLayout, tuple[int, ...]] | None:
    """Identify (damaged_replica, healthy_peer, failed_TP_indices_in_damaged)."""

    failed_int = {int(d) for d in failed if str(d).isdigit()}
    if not failed_int:
        return None
    damaged_id: str | None = None
    failed_indices: list[int] = []
    for replica in replicas.values():
        for tp_index, rank in enumerate(replica.ranks):
            if int(rank) in failed_int:
                if damaged_id is None:
                    damaged_id = replica.replica_id
                if damaged_id != replica.replica_id:
                    # multi-replica damage — defer to other realizations
                    return None
                failed_indices.append(tp_index)
    if damaged_id is None:
        return None
    damaged = replicas[damaged_id]
    healthy = [
        layout for layout in replicas.values()
        if layout.replica_id != damaged_id
        and layout.tp_degree == damaged.tp_degree
        and not any(int(r) in failed_int for r in layout.ranks)
    ]
    if not healthy:
        return None
    return damaged, healthy[0], tuple(sorted(failed_indices))


def _axis_divisible(shape: tuple[int, ...] | None, k: int) -> bool:
    if not shape:
        return True
    if k <= 0:
        return False
    # heuristic: at least one dim must be divisible by k for sharding to be valid
    return any(int(dim) % k == 0 for dim in shape)


def _per_replica_tp_group_specs(
    *,
    replicas: dict[str, ReplicaLayout],
    epoch: int,
    transport: str,
) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for idx, replica_id in enumerate(sorted(replicas)):
        layout = replicas[replica_id]
        if layout.status == "dropped":
            continue
        out.append(
            {
                "id": f"tp:{epoch}:{replica_id}",
                "members": tuple(int(r) for r in layout.ranks[: layout.tp_degree]),
                "backend": "nccl",
                "purpose": "tensor_parallel",
                "epoch": int(epoch),
                "creation_order": idx,
                "transport": transport,
                "replica_id": replica_id,
                "tp_degree": int(layout.tp_degree),
            }
        )
    return out


def _tp_group_specs(mesh: MeshSpec, *, epoch: int, transport: str) -> list[dict[str, object]]:
    if "tp" not in mesh.axis_names:
        return []
    tp_index = mesh.axis_names.index("tp")
    dp_index = mesh.axis_names.index("dp") if "dp" in mesh.axis_names else None
    coordinates = _mesh_coordinates(mesh)
    groups: dict[int, list[int]] = {}
    for device_id, coord in coordinates.items():
        if not str(device_id).isdigit():
            continue
        key = coord[dp_index] if dp_index is not None else 0
        if coord[tp_index] < mesh.shape[tp_index]:
            groups.setdefault(key, []).append(int(device_id))
    return [
        {
            "id": f"tp:{epoch}:{idx}",
            "members": tuple(sorted(members)),
            "backend": "nccl",
            "purpose": "tensor_parallel",
            "epoch": epoch,
            "creation_order": idx,
            "transport": transport,
        }
        for idx, (_key, members) in enumerate(sorted(groups.items()))
    ]


def _mesh_axis_types(state: LayoutState) -> tuple[str, ...]:
    kind_by_axis: dict[str, str] = {}
    for realization in state.realizations:
        mapped = {
            "data_parallel": "Replicated",
            "tensor_parallel": "Sharded",
            "fsdp": "Sharded",
            "hsdp": "Sharded",
            "pipeline_parallel": "Staged",
            "context_parallel": "Sharded",
            "expert_parallel": "Sharded",
        }.get(realization.kind, realization.kind)
        for axis in realization.axes:
            kind_by_axis[str(axis)] = mapped
    return tuple(kind_by_axis.get(axis, "Replicated") for axis in state.mesh.axis_names)


@dataclass(frozen=True)
class RectangularReshapeRealization:
    """Reshape a 2D ``(DP, TP)`` mesh into a different ``(DP', TP')`` of
    smaller total rank count after a fault.

    Where the existing realizations only modify ONE axis at a time —
    ``tp_reduced_shape_repair`` shrinks one DP row's TP (asymmetric mesh,
    needs the heterogeneous gradient reducer); ``dp:drop_structural_unit``
    drops a whole DP row (loses TP-old ranks of capacity) — this
    realization considers every clean rectangular factorization of the
    survivor count and emits the homogeneous reshape candidates.

    For ``(4, 4) → 15 survivors`` the candidates are:

      ``(15, 1)``  pure DP, no TP
      ``(5, 3)``   the marquee case: one DP replica grows, TP shrinks
      ``(3, 5)``   inverse: TP grows, DP shrinks
      ``(1, 15)``  pure TP, no DP

    Each is gated on:
      - the new TP_NEW dividing every PARAM region's first dim
      - backend ``dtensor_tp_reshard`` + ``pytorch_bridge_pg``
        (no ``logical_reducer`` needed — the post-recovery mesh is
        homogeneous)

    Cost: dominated by ``data_movement`` (the seam re-shards every PARAM
    onto a new mesh; bytes ≈ full state, distributed across the bridge-PG)
    and ``recovery_time`` (one batched bridge broadcast per dtype). The
    decisive cost-model property is ``heterogeneity = 0.0`` — the new
    layout doesn't pay the asymmetric-mesh penalty that
    ``tp_reduced_shape_repair`` pays.
    """

    dp_axis: str = "dp"
    tp_axis: str = "tp"
    name: str = "rect0"
    kind: str = "rectangular_reshape"
    params: dict[str, object] = field(default_factory=dict)

    @property
    def axes(self) -> tuple[str, ...]:
        return (self.dp_axis, self.tp_axis)

    def propose(
        self,
        state: LayoutState,
        events: tuple[ResourceEvent, ...],
        policy: RecoveryPolicy,
    ) -> tuple[TargetLayout, ...]:
        if not policy.allows(RepairKind.RESHARD):
            return ()
        # Only fires on a 2D rectangular mesh with both dp and tp axes
        # present; multi-axis (DP×TP×PP) is left to other realizations.
        if self.dp_axis not in state.mesh.axis_names:
            return ()
        if self.tp_axis not in state.mesh.axis_names:
            return ()

        failed = _failed_device_ids(state, events)
        if not failed:
            return ()

        survivors = [
            d for d in state.mesh.device_ids if d not in failed
        ]
        if len(survivors) <= 0:
            return ()

        # Every PARAM region with a populated shape constrains the legal TP_NEW.
        param_first_dims: list[int] = []
        for region in state.regions.values():
            kind_str = str(getattr(region, "kind", "")).lower()
            if "param" not in kind_str or "optimizer" in kind_str:
                continue
            shape = getattr(region, "shape", None)
            if shape:
                param_first_dims.append(int(shape[0]))

        # Enumerate factorizations DP_NEW × TP_NEW = N_survivors,
        # excluding the degenerate single-axis ones (DP=1 or TP=1) and
        # the unchanged shape — those are handled by other realizations.
        old_dp = state.mesh.axis(self.dp_axis).size
        old_tp = state.mesh.axis(self.tp_axis).size
        candidates: list[tuple[int, int]] = []
        n = len(survivors)
        for tp_new in range(1, n + 1):
            if n % tp_new:
                continue
            dp_new = n // tp_new
            if (dp_new, tp_new) == (old_dp, old_tp):
                continue  # not a recovery — same shape
            if dp_new < int(policy.min_axes.get(self.dp_axis, 1)):
                continue
            if tp_new < int(policy.min_axes.get(self.tp_axis, 1)):
                continue
            # TP_NEW must divide every PARAM region's first dim; otherwise
            # the seam reshard fails on tensor-shape mismatch.
            if param_first_dims and any(d % tp_new for d in param_first_dims):
                continue
            candidates.append((dp_new, tp_new))

        if not candidates:
            return ()

        targets: list[TargetLayout] = []
        bytes_total = _estimated_state_bytes(state)
        # The bridge-PG broadcasts via cross-mesh reshard; bytes moved is
        # roughly the full state divided across the new TP shards.
        for dp_new, tp_new in candidates:
            new_mesh = state.mesh.with_axis_size(self.dp_axis, dp_new, tuple(survivors))
            # ``with_axis_size`` only sets one axis; we also need TP_NEW
            # in the new mesh. Build explicitly.
            new_mesh = MeshSpec(
                name=state.mesh.name,
                axes=(
                    AxisSpec(self.dp_axis, dp_new,
                             min_size=int(policy.min_axes.get(self.dp_axis, 1))),
                    AxisSpec(self.tp_axis, tp_new,
                             min_size=int(policy.min_axes.get(self.tp_axis, 1))),
                ),
                device_ids=tuple(survivors),
            )
            target_state = replace(
                state,
                organization=replace(state.organization, meshes={state.mesh.name: new_mesh}),
                devices=_mark_dropped_devices(state, tuple(failed), tuple(failed)),
                epoch=state.epoch + 1,
            )

            forward_inputs = {
                "axis_pair": (self.dp_axis, self.tp_axis),
                "source_shape": (old_dp, old_tp),
                "target_shape": (dp_new, tp_new),
                "survivors": list(survivors),
                "failed": list(failed),
            }
            inverse_inputs = {
                "axis_pair": (self.dp_axis, self.tp_axis),
                "source_shape": (dp_new, tp_new),
                "target_shape": (old_dp, old_tp),
                "survivors": list(state.mesh.device_ids),
                "failed": [],
            }

            ops = (
                TransitionIROp(
                    f"quiesce-rect:{dp_new}x{tp_new}",
                    OpKind.QUIESCE,
                    {"survivors": list(survivors)},
                ),
                TransitionIROp(
                    f"build-rect-mesh:{dp_new}x{tp_new}",
                    OpKind.BUILD_DEVICE_MESH,
                    {
                        "mesh_shape": (dp_new, tp_new),
                        "mesh_dim_names": (self.dp_axis, self.tp_axis),
                        "device_ids": list(survivors),
                    },
                ),
                TransitionIROp(
                    f"reshard-rect:{dp_new}x{tp_new}",
                    OpKind.RESHARD_DTENSOR,
                    forward_inputs,
                    destructive=True,
                    compensating_op=TransitionIROp(
                        f"reshard-rect:{dp_new}x{tp_new}:inverse",
                        OpKind.RESHARD_DTENSOR,
                        inverse_inputs,
                        destructive=True,
                    ),
                ),
                TransitionIROp(
                    f"rebuild-rect-modules:{dp_new}x{tp_new}",
                    OpKind.REBUILD_LOCAL_MODULES,
                    {"new_dp": dp_new, "new_tp": tp_new},
                ),
                TransitionIROp(
                    f"commit-rect:{dp_new}x{tp_new}",
                    OpKind.COMMIT_EPOCH,
                    {"epoch": target_state.epoch},
                ),
            )

            cost_terms = _cost.estimate_drop_unit(
                bytes_to_rebuild=bytes_total,
                failed_count=len(failed),
                total_count=len(state.mesh.device_ids),
            )
            # The post-recovery mesh is homogeneous (the rect reshape's
            # advantage over ``tp_reduced_shape_repair``), but we still use
            # the ``heterogeneity`` term to bias toward shapes close to the
            # original. ``aspect_distance`` is the L1 distance from the
            # original mesh shape, normalized so a single-axis swap of 1
            # costs ~0.1 while a degenerate flatten to (N, 1) costs 0.7+.
            # This is what makes ``(5, 3)`` beat ``(15, 1)`` when both
            # preserve the same survivor count.
            aspect_distance = abs(dp_new - old_dp) + abs(tp_new - old_tp)
            normalized = aspect_distance / float(old_dp + old_tp)
            cost_terms["heterogeneity"] = float(normalized)

            targets.append(
                TargetLayout(
                    id=f"rectangular_reshape:{old_dp}x{old_tp}_to_{dp_new}x{tp_new}",
                    action=RepairKind.RESHARD.value,
                    state=target_state,
                    ops=ops,
                    required_backend_features=("dtensor_tp_reshard", "pytorch_bridge_pg"),
                    cost_terms=cost_terms,
                    explanation=(
                        f"reshape mesh from ({old_dp},{old_tp})={old_dp*old_tp} ranks to "
                        f"({dp_new},{tp_new})={dp_new*tp_new} ranks via cross-mesh "
                        f"DTensor reshard; post-recovery mesh is homogeneous"
                    ),
                    metadata={
                        "source_shape": [old_dp, old_tp],
                        "target_shape": [dp_new, tp_new],
                        "failed": list(failed),
                        "survivors": list(survivors),
                        "scope": "cohort",
                    },
                )
            )
        return tuple(targets)


def default_realizations(state: LayoutState | None = None) -> tuple[Realization, ...]:
    realizations: list[Realization] = [DataParallel()]
    # Auto-register the rectangular reshape realization whenever the mesh
    # has both dp and tp axes — its propose() guards return () otherwise.
    if state is not None and {"dp", "tp"} <= set(state.mesh.axis_names):
        realizations.append(RectangularReshapeRealization())
    if state is not None:
        for spec in state.realizations:
            if spec.kind == "data_parallel":
                continue
            if spec.kind == "tensor_parallel":
                axis = spec.axes[0] if spec.axes else "tp"
                realizations.append(
                    TensorParallelRealization(axis=axis, name=spec.name, params=dict(spec.params))
                )
                continue
            if spec.kind == "pipeline_parallel":
                axis = spec.axes[0] if spec.axes else "pp"
                realizations.append(
                    PipelineParallelRealization(
                        axis=axis,
                        name=spec.name,
                        num_layers=spec.params.get("num_layers"),
                        params=dict(spec.params),
                    )
                )
                continue
            if spec.kind in {"fsdp", "hsdp"}:
                # Real live-reshard realization. The shard axis is the last
                # in spec.axes; if a replicated axis is given (HSDP), it sits
                # before the shard axis in the mesh.
                shard_axis = spec.axes[-1] if spec.axes else "fsdp"
                replicated = spec.axes[0] if (spec.kind == "hsdp" and len(spec.axes) >= 2) else None
                realizations.append(
                    FSDPRealization(
                        axis=shard_axis,
                        name=spec.name,
                        kind=spec.kind,
                        replicated_axis=replicated,
                        params=dict(spec.params),
                    )
                )
                continue
            if spec.kind in {"context_parallel", "expert_parallel"}:
                realizations.append(
                    PlanningOnlyRealization(spec.name, spec.kind, spec.axes, dict(spec.params))
                )
    return tuple(realizations)


def TensorParallel(axis: str = "tp", **params) -> TensorParallelRealization:
    return TensorParallelRealization(axis=axis, params=dict(params))


def FSDPParallel(axis: str = "fsdp", replicated_axis: str | None = None, **params) -> "FSDPRealization":
    return FSDPRealization(
        axis=axis, kind="fsdp", replicated_axis=replicated_axis, params=dict(params)
    )


def HSDPParallel(
    shard_axis: str = "fsdp",
    replica_axis: str = "dp",
    **params,
) -> "FSDPRealization":
    return FSDPRealization(
        axis=shard_axis,
        name="hsdp0",
        kind="hsdp",
        replicated_axis=replica_axis,
        params=dict(params),
    )


def _contiguous_assignment(num_layers: int, ranks: tuple[int, ...]) -> list[int]:
    """Pure-Python mirror of ``Staged.contiguous_assignment``.

    Distributes ``num_layers`` evenly across ``ranks`` in stage order; any
    remainder layers go to the earliest stages.
    """
    if not ranks:
        raise ValueError("ranks must be non-empty")
    base, extra = divmod(num_layers, len(ranks))
    out: list[int] = []
    for i, r in enumerate(ranks):
        chunk = base + (1 if i < extra else 0)
        out.extend([int(r)] * chunk)
    return out


def _plan_shrink_assignment(
    current_assignment: list[int],
    pipeline_ranks: tuple[int, ...],
    dropped_rank: int,
) -> list[int]:
    """Pure-Python pipeline shrink assignment used by the planner.

    Inlined here so the realization has no torch dependency.
    """
    if dropped_rank not in pipeline_ranks:
        raise ValueError(f"{dropped_rank} not in pipeline ranks {pipeline_ranks}")
    survivors = tuple(r for r in pipeline_ranks if r != dropped_rank)
    if not survivors:
        raise ValueError("cannot shrink to zero stages")
    return _contiguous_assignment(len(current_assignment), survivors)


@dataclass(frozen=True)
class PipelineParallelRealization:
    """Real PP realization (replaces the prior ``PlanningOnlyRealization`` wrapper).

    Emits a 5-op tuple per loss event on the pipeline axis:

        QUIESCE → MIGRATE_PP_LAYERS(destructive, +compensating_op)
               → REBUILD_PIPELINE_SCHEDULE → UPDATE_PIPELINE_RANKS → COMMIT_EPOCH

    Reads the current layer→rank assignment from
    ``state.metadata["layer_assignments"][axis]``; falls back to a contiguous
    assignment over the current axis size when not yet populated.
    """

    axis: str = "pp"
    name: str = "pp0"
    kind: str = "pipeline_parallel"
    num_layers: int | None = None
    params: dict[str, object] = field(default_factory=dict)

    @property
    def axes(self) -> tuple[str, ...]:
        return (self.axis,)

    def _current_assignment(self, state: LayoutState, pipeline_ranks: tuple[int, ...]) -> list[int]:
        layer_assignments = (state.metadata or {}).get("layer_assignments") or {}
        existing = layer_assignments.get(self.axis)
        if existing:
            return list(existing)
        n_layers = (
            int(self.num_layers)
            if self.num_layers is not None
            else int(self.params.get("num_layers", len(pipeline_ranks)))
        )
        return _contiguous_assignment(n_layers, pipeline_ranks)

    def propose(
        self,
        state: LayoutState,
        events: tuple[ResourceEvent, ...],
        policy: RecoveryPolicy,
    ) -> tuple[TargetLayout, ...]:
        if self.axis not in state.mesh.axis_names:
            return ()
        # Skip degenerate pipelines (pp_size <= 1): no real PP, nothing to
        # migrate, and the prior fallthrough produced a geometrically-
        # inconsistent mesh that C_LAYOUT_VALID had to reject.
        try:
            pp_axis_size = int(state.mesh.axis(self.axis).size)
        except KeyError:
            return ()
        if pp_axis_size <= 1:
            return ()
        failed = _failed_device_ids(state, events)
        if not failed:
            return ()

        out: list[TargetLayout] = []

        # Pipeline ranks are the unique pp-axis coordinates' first device_id
        # representatives. For a pure-PP mesh this is identity; for multi-axis
        # meshes we restrict to the pp axis.
        coordinates = _mesh_coordinates(state.mesh)
        pp_index = state.mesh.axis_names.index(self.axis)
        seen_pp_values: set[int] = set()
        pipeline_ranks: list[int] = []
        for device_id, coord in coordinates.items():
            if not str(device_id).isdigit():
                continue
            pp_value = coord[pp_index]
            if pp_value in seen_pp_values:
                continue
            seen_pp_values.add(pp_value)
            pipeline_ranks.append(int(device_id))
        pipeline_ranks_tuple = tuple(pipeline_ranks)
        if not pipeline_ranks_tuple:
            return ()

        if policy.allows(RepairKind.DROP_STRUCTURAL_UNIT):
            out.extend(self._migrate_candidates(state, failed, pipeline_ranks_tuple, policy))

        # Always include the checkpoint fallback so the planner can compare cost.
        if policy.allows(RepairKind.RESTORE_CHECKPOINT):
            out.extend(self._checkpoint_fallback(state, policy))

        return tuple(out)

    def _migrate_candidates(
        self,
        state: LayoutState,
        failed: tuple[str, ...],
        pipeline_ranks: tuple[int, ...],
        policy: RecoveryPolicy,
    ) -> list[TargetLayout]:
        targets: list[TargetLayout] = []
        current_assignment = self._current_assignment(state, pipeline_ranks)
        for failed_device in failed:
            if not str(failed_device).isdigit():
                continue
            failed_rank = int(failed_device)
            if failed_rank not in pipeline_ranks:
                continue
            survivors = tuple(r for r in pipeline_ranks if r != failed_rank)
            if not survivors:
                continue
            min_size = policy.min_axes.get(self.axis, 1)
            if len(survivors) < max(1, min_size):
                continue

            try:
                new_assignment = _plan_shrink_assignment(
                    current_assignment, pipeline_ranks, failed_rank
                )
            except ValueError:
                continue

            survivor_devices = tuple(str(r) for r in survivors)
            new_mesh = state.mesh.with_axis_size(
                self.axis, len(survivors), survivor_devices
            )
            updated_metadata = dict(state.metadata or {})
            assignments = dict(updated_metadata.get("layer_assignments") or {})
            assignments[self.axis] = list(new_assignment)
            updated_metadata["layer_assignments"] = assignments
            target_state = replace(
                state,
                organization=replace(state.organization, meshes={state.mesh.name: new_mesh}),
                devices=_mark_dropped_devices(state, (str(failed_rank),), failed),
                epoch=state.epoch + 1,
                metadata=updated_metadata,
            )

            inverse = TransitionIROp(
                f"migrate-pp:inverse:{failed_rank}",
                OpKind.MIGRATE_PP_LAYERS,
                {
                    "new_assignment": list(current_assignment),
                    "surviving_ranks": list(pipeline_ranks),
                    "axis": self.axis,
                },
                destructive=True,
            )
            ops = (
                TransitionIROp(
                    f"quiesce-pp:{failed_rank}",
                    OpKind.QUIESCE,
                    {"survivors": survivor_devices},
                ),
                TransitionIROp(
                    f"migrate-pp:{failed_rank}",
                    OpKind.MIGRATE_PP_LAYERS,
                    {
                        "new_assignment": list(new_assignment),
                        "old_assignment": list(current_assignment),
                        "surviving_ranks": list(survivors),
                        "axis": self.axis,
                    },
                    destructive=True,
                    compensating_op=inverse,
                ),
                TransitionIROp(
                    f"rebuild-pp-schedule:{failed_rank}",
                    OpKind.REBUILD_PIPELINE_SCHEDULE,
                    {"axis": self.axis, "num_stages": len(survivors)},
                ),
                TransitionIROp(
                    f"update-pp-ranks:{failed_rank}",
                    OpKind.UPDATE_PIPELINE_RANKS,
                    {"surviving_ranks": list(survivors), "axis": self.axis},
                ),
                TransitionIROp(
                    f"commit-pp:{failed_rank}",
                    OpKind.COMMIT_EPOCH,
                    {"epoch": target_state.epoch},
                ),
            )
            moves_count = sum(
                1 for old, new in zip(current_assignment, new_assignment) if old != new
            )
            targets.append(
                TargetLayout(
                    id=f"pipeline_parallel:migrate:{failed_rank}",
                    action=RepairKind.DROP_STRUCTURAL_UNIT.value,
                    state=target_state,
                    ops=ops,
                    required_backend_features=("pipeline_p2p",),
                    cost_terms=_cost.estimate_pp_migrate(
                        bytes_to_move=(
                            moves_count * _estimated_state_bytes(state)
                            // max(len(pipeline_ranks), 1)
                        ),
                        moves_count=moves_count,
                        failed_count=1,
                        total_count=len(pipeline_ranks),
                    ),
                    explanation=(
                        f"shrink pipeline by dropping rank {failed_rank}; redistribute "
                        f"{moves_count} layer(s) across {len(survivors)} surviving stages"
                    ),
                    metadata={
                        "failed_rank": failed_rank,
                        "old_assignment": list(current_assignment),
                        "new_assignment": list(new_assignment),
                        "moves": moves_count,
                        "surviving_ranks": list(survivors),
                        "scope": "local",
                    },
                )
            )
        return targets

    def _checkpoint_fallback(
        self, state: LayoutState, policy: RecoveryPolicy
    ) -> list[TargetLayout]:
        checkpoint = state.checkpoints.latest_committed()
        if checkpoint is None:
            return []
        target_state = replace(state, epoch=state.epoch + 1)
        ops = (
            TransitionIROp(
                "wait-checkpoint",
                OpKind.WAIT_CHECKPOINT_COMMIT,
                {"required": True},
            ),
            TransitionIROp(
                "load-checkpoint",
                OpKind.LOAD_CHECKPOINT,
                {"checkpoint_id": checkpoint.id, "path": checkpoint.path},
                destructive=True,
            ),
            TransitionIROp("commit-pp-restore", OpKind.COMMIT_EPOCH, {"epoch": target_state.epoch}),
        )
        return [
            TargetLayout(
                id=f"pipeline_parallel:restore:{self.axis}",
                action=RepairKind.RESTORE_CHECKPOINT.value,
                state=target_state,
                ops=ops,
                required_sources=("durable_checkpoint",),
                cost_terms=_cost.estimate_checkpoint_restore(
                    bytes_to_restore=_estimated_state_bytes(state),
                ),
                explanation="restore pipeline-parallel layout from latest committed checkpoint",
                metadata={
                    "checkpoint_id": checkpoint.id,
                    "checkpoint_committed": True,
                    "scope": "cohort",
                },
            )
        ]


def PipelineParallel(axis: str = "pp", **params) -> PipelineParallelRealization:
    num_layers = params.pop("num_layers", None)
    return PipelineParallelRealization(axis=axis, num_layers=num_layers, params=dict(params))


@dataclass(frozen=True)
class FSDPRealization:
    """FSDP/HSDP recovery via cross-mesh DTensor reshard.

    On a ``loss`` event affecting the FSDP shard axis, emits a candidate that
    shrinks the shard mesh to the surviving ranks and reshards every
    FSDP-sharded DTensor onto the smaller mesh in one batched bridge
    broadcast (the seam exposed by ``vendor/pytorch/torch/distributed/_fluidft.py:reshard_dtensors_batched``).

    The live path requires the backend feature ``fully_shard_dtensor`` —
    FSDP2's per-parameter DTensor wrapping. Legacy FSDP1 (``FlatParameter``)
    has no DTensor surface and cannot be live-resharded without further
    PyTorch fork extension; for those backends the planner falls back to
    the checkpoint-restore candidate emitted alongside.

    Op tuple per live candidate:

        QUIESCE → BUILD_DEVICE_MESH(new shrunken)
               → RESHARD_DTENSOR(destructive, +compensating_op = inverse reshard)
               → REBUILD_LOCAL_MODULES → COMMIT_EPOCH
    """

    axis: str = "fsdp"
    name: str = "fsdp0"
    kind: str = "fsdp"
    replicated_axis: str | None = None
    params: dict[str, object] = field(default_factory=dict)

    @property
    def axes(self) -> tuple[str, ...]:
        if self.replicated_axis is None:
            return (self.axis,)
        return (self.replicated_axis, self.axis)

    def propose(
        self,
        state: LayoutState,
        events: tuple[ResourceEvent, ...],
        policy: RecoveryPolicy,
    ) -> tuple[TargetLayout, ...]:
        if self.axis not in state.mesh.axis_names:
            return ()
        try:
            shard_axis_size = int(state.mesh.axis(self.axis).size)
        except KeyError:
            return ()
        if shard_axis_size <= 1:
            return ()
        failed = _failed_device_ids(state, events)
        if not failed:
            return ()

        out: list[TargetLayout] = []
        if policy.allows(RepairKind.DROP_STRUCTURAL_UNIT):
            out.extend(self._live_reshard_candidates(state, failed, policy))
        # Always also emit the checkpoint fallback so the planner can pick
        # whichever is cheapest given backend features.
        if policy.allows(RepairKind.RESTORE_CHECKPOINT):
            out.extend(self._checkpoint_fallback(state, policy))
        return tuple(out)

    def _live_reshard_candidates(
        self,
        state: LayoutState,
        failed: tuple[str, ...],
        policy: RecoveryPolicy,
    ) -> list[TargetLayout]:
        """Build the live cross-mesh reshard candidate.

        Constructs the new shrunken mesh on surviving ranks, emits a single
        batched RESHARD_DTENSOR with a symmetric compensating_op (reshard
        back to the source mesh on abort).
        """
        survivors = tuple(
            d for d in state.mesh.device_ids if d not in failed
        )
        if not survivors:
            return []
        new_shard_size = len(survivors) // max(
            int(state.mesh.axis(self.replicated_axis).size) if self.replicated_axis else 1,
            1,
        ) if self.replicated_axis else len(survivors)
        if new_shard_size < 1:
            return []
        # Source-mesh and target-mesh tags are stashed in metadata so the
        # executor's `_reshard_dtensor` handler picks them up via `dtensor_target_mesh`.
        source_mesh_tag = {
            "shape": list(state.mesh.shape),
            "axis_names": list(state.mesh.axis_names),
            "device_ids": list(state.mesh.device_ids),
        }
        target_mesh = state.mesh.with_axis_size(self.axis, new_shard_size, survivors)
        target_mesh_tag = {
            "shape": list(target_mesh.shape),
            "axis_names": list(target_mesh.axis_names),
            "device_ids": list(target_mesh.device_ids),
        }
        target_state = replace(
            state,
            organization=replace(state.organization, meshes={state.mesh.name: target_mesh}),
            epoch=state.epoch + 1,
        )

        forward_inputs = {
            "axis": self.axis,
            "source_mesh": source_mesh_tag,
            "target_mesh": target_mesh_tag,
            "survivors": list(survivors),
            "failed": list(failed),
        }
        # The inverse reshard restores onto the original mesh. Same op kind,
        # mirrored mesh tags — exactly the round-trip C_TRANSACTIONAL checks.
        inverse_inputs = {
            "axis": self.axis,
            "source_mesh": target_mesh_tag,
            "target_mesh": source_mesh_tag,
            "survivors": list(state.mesh.device_ids),
            "failed": [],
        }

        ops = (
            TransitionIROp(
                f"quiesce-fsdp:{self.axis}",
                OpKind.QUIESCE,
                {"axis": self.axis, "survivors": list(survivors)},
            ),
            TransitionIROp(
                f"build-fsdp-mesh:{self.axis}",
                OpKind.BUILD_DEVICE_MESH,
                {
                    "mesh_shape": tuple(target_mesh.shape),
                    "mesh_dim_names": tuple(target_mesh.axis_names),
                    "device_ids": list(target_mesh.device_ids),
                },
            ),
            TransitionIROp(
                f"reshard-fsdp:{self.axis}",
                OpKind.RESHARD_DTENSOR,
                forward_inputs,
                destructive=True,
                compensating_op=TransitionIROp(
                    f"reshard-fsdp:{self.axis}:inverse",
                    OpKind.RESHARD_DTENSOR,
                    inverse_inputs,
                    destructive=True,
                ),
            ),
            TransitionIROp(
                f"rebuild-fsdp-modules:{self.axis}",
                OpKind.REBUILD_LOCAL_MODULES,
                {"axis": self.axis, "new_shard_degree": new_shard_size},
            ),
            TransitionIROp(
                f"commit-fsdp:{self.axis}",
                OpKind.COMMIT_EPOCH,
                {"epoch": target_state.epoch},
            ),
        )

        # Bytes moved over the bridge: the entire FSDP-sharded state, since
        # cross-mesh reshard rebuilds every shard on the new geometry.
        bytes_to_move = _estimated_state_bytes(state)
        cost_terms = _cost.estimate_drop_unit(
            bytes_to_rebuild=bytes_to_move,
            failed_count=len(failed),
            total_count=len(state.mesh.device_ids),
        )

        return [
            TargetLayout(
                id=f"{self.kind}:live_reshard:{self.axis}:{new_shard_size}",
                action=RepairKind.DROP_STRUCTURAL_UNIT.value,
                state=target_state,
                ops=ops,
                required_backend_features=("fully_shard_dtensor", "pytorch_bridge_pg"),
                cost_terms=cost_terms,
                explanation=(
                    f"shrink FSDP shard axis {self.axis} from "
                    f"{len(state.mesh.device_ids)} to {len(survivors)} via batched "
                    f"cross-mesh DTensor reshard"
                ),
                metadata={
                    "axis": self.axis,
                    "new_shard_degree": new_shard_size,
                    "failed": list(failed),
                    "survivors": list(survivors),
                    "planning_only": False,
                    "scope": "cohort",
                },
            )
        ]

    def _checkpoint_fallback(
        self,
        state: LayoutState,
        policy: RecoveryPolicy,
    ) -> list[TargetLayout]:
        target = replace(state, epoch=state.epoch + 1)
        ops = (
            TransitionIROp(
                f"wait-checkpoint-fsdp:{self.axis}",
                OpKind.WAIT_CHECKPOINT_COMMIT,
                {"required": True},
            ),
            TransitionIROp(
                f"load-checkpoint-fsdp:{self.axis}",
                OpKind.LOAD_CHECKPOINT,
                {"axis": self.axis, "path": "latest_committed_checkpoint"},
                destructive=True,
            ),
            TransitionIROp(
                f"commit-fsdp-restore:{self.axis}",
                OpKind.COMMIT_EPOCH,
                {"epoch": target.epoch},
            ),
        )
        return [
            TargetLayout(
                id=f"{self.kind}:restore:{self.axis}",
                action=RepairKind.RESTORE_CHECKPOINT.value,
                state=target,
                ops=ops,
                required_sources=("durable_checkpoint",),
                cost_terms=_cost.estimate_repartition_planning_only(
                    bytes_to_restore=_estimated_state_bytes(state),
                ),
                explanation=(
                    f"{self.kind} checkpoint fallback for runtimes lacking "
                    "fully_shard_dtensor (e.g. legacy FSDP1 FlatParameter)"
                ),
                metadata={"axis": self.axis, "planning_only": True, "scope": "cohort"},
            )
        ]


def ContextParallel(axis: str = "cp", **params) -> PlanningOnlyRealization:
    return PlanningOnlyRealization("cp0", "context_parallel", (axis,), dict(params))


def ExpertParallel(axis: str = "ep", **params) -> PlanningOnlyRealization:
    return PlanningOnlyRealization("ep0", "expert_parallel", (axis,), dict(params))


__all__ = [
    "ContextParallel",
    "DataParallel",
    "ExpertParallel",
    "FSDPParallel",
    "FSDPRealization",
    "HSDPParallel",
    "PipelineParallel",
    "PipelineParallelRealization",
    "RectangularReshapeRealization",
    "PlanningOnlyRealization",
    "Realization",
    "TargetLayout",
    "TensorParallel",
    "TensorParallelRealization",
    "default_realizations",
]
