"""Core recoverable layout-state model for Fluid-RLC v0.1."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from functools import reduce
from operator import mul
from typing import Any, Literal


DeviceId = str
RegionId = str
UnitId = str


class DeviceState(str, Enum):
    ACTIVE = "active"
    SPARE = "spare"
    FAILED = "failed"
    DRAINING = "draining"
    UNKNOWN = "unknown"
    DEGRADED = "degraded"


@dataclass(frozen=True)
class Degraded:
    alpha: float
    reason: str = "observed_slowdown"


@dataclass(frozen=True)
class Device:
    id: DeviceId
    node_id: str
    type: str = "GPU"
    memory_bytes: int = 0
    flops_estimate: float = 1.0
    state: DeviceState = DeviceState.ACTIVE
    global_rank: int | None = None
    local_rank: int | None = None
    fault_domain: dict[str, str] = field(default_factory=dict)
    degraded: Degraded | None = None

    @property
    def active_like(self) -> bool:
        return self.state in {DeviceState.ACTIVE, DeviceState.DEGRADED}

    @property
    def alpha(self) -> float:
        if self.degraded is not None:
            return float(self.degraded.alpha)
        if self.state is DeviceState.DEGRADED:
            return 0.5
        if self.state is DeviceState.FAILED:
            return 0.0
        return 1.0


@dataclass(frozen=True)
class LinkInfo:
    kind: Literal["NVLINK", "PCIE", "IB", "ETH", "NONE"] = "NONE"
    bw_gbps: float = 0.0
    latency_us: float = 0.0


@dataclass(frozen=True)
class TopologyGraph:
    links: dict[tuple[DeviceId, DeviceId], LinkInfo] = field(default_factory=dict)
    fault_domains: dict[str, set[DeviceId]] = field(default_factory=dict)


@dataclass(frozen=True)
class AxisSpec:
    name: str
    size: int
    min_size: int = 1
    valid_sizes: set[int] | Literal["auto"] = "auto"

    def candidates_below(self) -> tuple[int, ...]:
        if self.valid_sizes == "auto":
            return tuple(k for k in range(self.min_size, self.size) if self.size % k == 0)
        return tuple(sorted(k for k in self.valid_sizes if self.min_size <= k < self.size))


def Axis(
    size: int,
    *,
    min_size: int = 1,
    valid_sizes: set[int] | Literal["auto"] = "auto",
    name: str = "",
) -> AxisSpec:
    """User-facing axis builder.

    Axis names are handles only; runtime semantics come from realizations.
    """

    return AxisSpec(name=name, size=int(size), min_size=int(min_size), valid_sizes=valid_sizes)


@dataclass(frozen=True)
class Shard:
    dim: int


@dataclass(frozen=True)
class Replicate:
    pass


@dataclass(frozen=True)
class Partial:
    op: str = "sum"


class AxisCollection:
    """Tuple-like mesh-axis collection that is also the ``MeshSpec.axes`` builder."""

    def __init__(
        self,
        axes: tuple[AxisSpec, ...] = (),
        *,
        mesh_name: str = "train",
        device_ids: tuple[DeviceId, ...] = (),
    ) -> None:
        self._axes = tuple(axes)
        self._mesh_name = mesh_name
        self._device_ids = tuple(device_ids)

    def __call__(self, **axes: AxisSpec | int) -> "MeshSpec":
        normalized: list[AxisSpec] = []
        for name, axis in axes.items():
            if isinstance(axis, int):
                normalized.append(AxisSpec(name=name, size=axis))
            else:
                normalized.append(replace(axis, name=name) if not axis.name else axis)
        shape = tuple(axis.size for axis in normalized)
        count = reduce(mul, shape, 1) if shape else 0
        device_ids = self._device_ids or tuple(str(rank) for rank in range(count))
        return MeshSpec(self._mesh_name, tuple(normalized), device_ids)

    def __iter__(self):
        return iter(self._axes)

    def __len__(self) -> int:
        return len(self._axes)

    def __getitem__(self, idx):
        return self._axes[idx]

    def __bool__(self) -> bool:
        return bool(self._axes)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, AxisCollection):
            return self._axes == other._axes
        if isinstance(other, tuple):
            return self._axes == other
        return False

    def __repr__(self) -> str:
        return repr(self._axes)

    def as_tuple(self) -> tuple[AxisSpec, ...]:
        return self._axes


@dataclass(frozen=True)
class MeshSpec:
    name: str
    axes: tuple[AxisSpec, ...] | AxisCollection = ()
    device_ids: tuple[DeviceId, ...] = ()

    def __post_init__(self) -> None:
        axes = self.axes
        if not isinstance(axes, AxisCollection):
            axes = AxisCollection(tuple(axes), mesh_name=self.name, device_ids=self.device_ids)
        object.__setattr__(self, "axes", axes)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(axis.size for axis in self.axes)

    @property
    def axis_names(self) -> tuple[str, ...]:
        return tuple(axis.name for axis in self.axes)

    def axis(self, name: str) -> AxisSpec:
        for axis in self.axes:
            if axis.name == name:
                return axis
        raise KeyError(name)

    def with_axis_size(self, name: str, size: int, device_ids: tuple[DeviceId, ...]) -> "MeshSpec":
        axes = tuple(
            replace(axis, size=int(size)) if axis.name == name else axis
            for axis in self.axes
        )
        return replace(self, axes=axes, device_ids=device_ids)


@dataclass(frozen=True)
class Organization:
    kind: Literal["rectangular_mesh", "piecewise_mesh", "role_graph"] = "rectangular_mesh"
    meshes: dict[str, MeshSpec] = field(default_factory=dict)
    role_graph: Any = None

    @property
    def primary_mesh(self) -> MeshSpec:
        if not self.meshes:
            raise ValueError("organization has no mesh")
        return next(iter(self.meshes.values()))


@dataclass(frozen=True)
class RealizationSpec:
    name: str
    kind: str
    axes: tuple[str, ...]
    params: dict[str, Any] = field(default_factory=dict)
    backend: str = "pytorch"


class RegionKind(str, Enum):
    PARAM = "param"
    OPTIMIZER = "optimizer"
    BUFFER = "buffer"
    RNG = "rng"
    SAMPLER = "sampler"
    SCHEDULER = "scheduler"
    GRAD_SCALER = "grad_scaler"
    ACTIVATION = "activation"
    KV_CACHE = "kv_cache"
    TRAJECTORY = "trajectory"
    CHECKPOINT = "checkpoint"


PreservationMode = Literal["exact", "replayable", "recompute", "discard"]


@dataclass(frozen=True)
class StateRegion:
    id: RegionId
    kind: RegionKind | str
    criticality: PreservationMode = "exact"
    fqn: str | None = None
    shape: tuple[int, ...] | None = None
    dtype: str | None = None
    owner_layout: str | None = None
    version: int = 0

    @property
    def critical(self) -> bool:
        return self.criticality != "discard"


@dataclass(frozen=True)
class StorageRef:
    kind: Literal["device", "cpu", "local_ssd", "remote_checkpoint", "peer", "recompute"]
    location: str
    rank: int | None = None
    device_id: DeviceId | None = None
    checkpoint_id: str | None = None


@dataclass(frozen=True)
class RecoverySource:
    kind: Literal[
        "live_owner",
        "peer_replica",
        "cpu_mirror",
        "local_ssd",
        "durable_checkpoint",
        "recompute",
        "erasure_code",
    ]
    ref: StorageRef
    freshness_epoch: int = 0
    committed: bool = True
    cost: float = 0.0


@dataclass(frozen=True)
class OwnershipTable:
    owners: dict[RegionId, set[StorageRef]] = field(default_factory=dict)


@dataclass(frozen=True)
class SourceTable:
    sources: dict[RegionId, list[RecoverySource]] = field(default_factory=dict)

    def for_region(self, region_id: RegionId) -> list[RecoverySource]:
        return list(self.sources.get(region_id, ()))


@dataclass(frozen=True)
class ProcessGroupSpec:
    id: str
    members: tuple[int, ...]
    backend: Literal["nccl", "gloo", "ucc"] = "nccl"
    purpose: str = "data"
    epoch: int = 0
    creation_order: int = 0


@dataclass(frozen=True)
class ProcessGroupRegistry:
    groups: tuple[ProcessGroupSpec, ...] = ()


@dataclass(frozen=True)
class BoundarySnapshot:
    id: str
    epoch: int
    global_step: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BoundaryStack:
    snapshots: tuple[BoundarySnapshot, ...] = ()

    @property
    def current(self) -> BoundarySnapshot | None:
        return self.snapshots[-1] if self.snapshots else None


class CheckpointStatus(str, Enum):
    REQUESTED = "requested"
    STAGED = "staged"
    UPLOADING = "uploading"
    COMMITTED = "committed"
    FAILED = "failed"


@dataclass(frozen=True)
class CheckpointRecord:
    id: str
    path: str
    step: int = 0
    epoch: int = 0
    status: CheckpointStatus = CheckpointStatus.REQUESTED
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def committed(self) -> bool:
        return self.status is CheckpointStatus.COMMITTED


@dataclass(frozen=True)
class CheckpointRegistry:
    records: tuple[CheckpointRecord, ...] = ()

    def latest_committed(self) -> CheckpointRecord | None:
        committed = [record for record in self.records if record.committed]
        if not committed:
            return None
        return max(committed, key=lambda r: (r.step, r.epoch, r.id))

    def add(self, record: CheckpointRecord) -> "CheckpointRegistry":
        return CheckpointRegistry(self.records + (record,))


class EventKind(str, Enum):
    LOSS = "loss"
    NODE_LOSS = "node_loss"
    DEGRADE = "degrade"
    JOIN = "join"
    PREEMPT = "preempt"
    CHECKPOINT_COMMITTED = "checkpoint_committed"
    CHECKPOINT_FAILED = "checkpoint_failed"
    USER_REQUESTED_REPLAN = "user_requested_replan"


@dataclass(frozen=True)
class ResourceEvent:
    id: str
    kind: EventKind | str
    subject: DeviceId | str | tuple[DeviceId | str, ...]
    observed_at: float = 0.0
    epoch_seen: int = 0
    payload: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def loss(cls, device_id: DeviceId, **payload: Any) -> "ResourceEvent":
        return cls(id=f"loss:{device_id}", kind=EventKind.LOSS, subject=device_id, payload=payload)

    @classmethod
    def degrade(cls, device_id: DeviceId, alpha: float, **payload: Any) -> "ResourceEvent":
        body = {"alpha": float(alpha), **payload}
        return cls(id=f"degrade:{device_id}", kind=EventKind.DEGRADE, subject=device_id, payload=body)

    @property
    def subjects(self) -> tuple[str, ...]:
        if isinstance(self.subject, tuple):
            return tuple(str(s) for s in self.subject)
        return (str(self.subject),)


@dataclass(frozen=True)
class LayoutState:
    devices: dict[DeviceId, Device]
    organization: Organization
    policy: Any
    topology: TopologyGraph = field(default_factory=TopologyGraph)
    placements: Any = None
    realizations: tuple[RealizationSpec, ...] = ()
    layout: Any = None
    regions: dict[RegionId, StateRegion] = field(default_factory=dict)
    ownership: OwnershipTable = field(default_factory=OwnershipTable)
    sources: SourceTable = field(default_factory=SourceTable)
    groups: ProcessGroupRegistry = field(default_factory=ProcessGroupRegistry)
    boundaries: BoundaryStack = field(default_factory=BoundaryStack)
    checkpoints: CheckpointRegistry = field(default_factory=CheckpointRegistry)
    epoch: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def mesh(self) -> MeshSpec:
        return self.organization.primary_mesh

    @property
    def active_devices(self) -> dict[DeviceId, Device]:
        return {k: d for k, d in self.devices.items() if d.active_like}

    def mark_events(self, events: tuple[ResourceEvent, ...]) -> "LayoutState":
        devices = dict(self.devices)
        failed: set[str] = set()
        node_failed: set[str] = set()
        degraded: dict[str, float] = {}
        for event in events:
            kind = str(event.kind)
            if kind.endswith("LOSS") or kind == EventKind.LOSS.value or kind == "loss":
                failed.update(event.subjects)
            elif kind == EventKind.NODE_LOSS.value or kind == "node_loss":
                node_failed.update(event.subjects)
            elif kind == EventKind.DEGRADE.value or kind == "degrade":
                degraded[event.subjects[0]] = float(event.payload.get("alpha", 1.0))
        for device_id, device in list(devices.items()):
            if device_id in failed or device.node_id in node_failed:
                devices[device_id] = replace(device, state=DeviceState.FAILED, degraded=None)
            elif device_id in degraded:
                devices[device_id] = replace(
                    device,
                    state=DeviceState.DEGRADED,
                    degraded=Degraded(alpha=degraded[device_id]),
                )
        return replace(self, devices=devices)


def simple_dp_state(
    world_size: int,
    *,
    policy: Any,
    device_type: str = "mock",
) -> LayoutState:
    devices = {
        str(rank): Device(
            id=str(rank),
            node_id="localhost",
            type=device_type,
            global_rank=rank,
            local_rank=rank,
            memory_bytes=16 * 1024**3,
        )
        for rank in range(world_size)
    }
    mesh = MeshSpec(
        name="train",
        axes=(AxisSpec("dp", world_size, min_size=1),),
        device_ids=tuple(devices),
    )
    regions = {
        "params": StateRegion("params", RegionKind.PARAM, "exact"),
        "optimizer": StateRegion("optimizer", RegionKind.OPTIMIZER, "exact"),
        "rng": StateRegion("rng", RegionKind.RNG, "replayable"),
        "sampler": StateRegion("sampler", RegionKind.SAMPLER, "replayable"),
    }
    sources = SourceTable(
        {
            region_id: [
                RecoverySource(
                    kind="live_owner",
                    ref=StorageRef(kind="device", location="all", device_id=None),
                )
            ]
            for region_id in regions
        }
    )
    return LayoutState(
        devices=devices,
        organization=Organization(meshes={"train": mesh}),
        realizations=(RealizationSpec("dp0", "data_parallel", ("dp",)),),
        regions=regions,
        sources=sources,
        policy=policy,
    )


__all__ = [
    "Axis",
    "AxisCollection",
    "AxisSpec",
    "BoundarySnapshot",
    "BoundaryStack",
    "CheckpointRecord",
    "CheckpointRegistry",
    "CheckpointStatus",
    "Degraded",
    "Device",
    "DeviceId",
    "DeviceState",
    "EventKind",
    "LayoutState",
    "LinkInfo",
    "MeshSpec",
    "Organization",
    "OwnershipTable",
    "Partial",
    "PreservationMode",
    "ProcessGroupRegistry",
    "ProcessGroupSpec",
    "RealizationSpec",
    "RecoverySource",
    "Replicate",
    "RegionId",
    "RegionKind",
    "ResourceEvent",
    "SourceTable",
    "Shard",
    "StateRegion",
    "StorageRef",
    "TopologyGraph",
    "UnitId",
    "simple_dp_state",
]
