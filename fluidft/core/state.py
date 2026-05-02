"""Core recoverable layout-state model for FluidFT v0.1."""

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


ReplicaStatus = Literal["active", "degraded", "repairing", "dropped"]


@dataclass(frozen=True)
class ReplicaLayout:
    """Per-DP-replica layout (`liverecovery.md` §5).

    Carries the replica's local TP degree and rank list so heterogeneous
    layouts (e.g. R0 at TP=4, R1 at TP=2) can be expressed first-class
    on the same world.
    """

    replica_id: str
    tp_degree: int
    ranks: tuple[int, ...]
    tp_group_id: str = ""
    status: ReplicaStatus = "active"
    work_weight: float = 1.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "replica_id": self.replica_id,
            "tp_degree": int(self.tp_degree),
            "ranks": list(self.ranks),
            "tp_group_id": self.tp_group_id,
            "status": self.status,
            "work_weight": float(self.work_weight),
        }


@dataclass(frozen=True)
class Organization:
    kind: Literal["rectangular_mesh", "piecewise_mesh", "role_graph"] = "rectangular_mesh"
    meshes: dict[str, MeshSpec] = field(default_factory=dict)
    role_graph: Any = None
    replicas: dict[str, ReplicaLayout] = field(default_factory=dict)

    @property
    def primary_mesh(self) -> MeshSpec:
        if not self.meshes:
            raise ValueError("organization has no mesh")
        return next(iter(self.meshes.values()))

    @property
    def is_heterogeneous(self) -> bool:
        if not self.replicas:
            return False
        sizes = {layout.tp_degree for layout in self.replicas.values() if layout.status != "dropped"}
        return len(sizes) > 1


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
class ShardIdentity:
    """Stable logical identity for one materialized shard of a state region."""

    logical_tensor_id: str
    region_id: RegionId
    fqn: str | None
    global_shape: tuple[int, ...]
    dtype: str | None
    placement: tuple[str, ...] = ()
    mesh_name: str = "train"
    mesh_axis_names: tuple[str, ...] = ()
    mesh_axis_types: tuple[str, ...] = ()
    mesh_shape: tuple[int, ...] = ()
    shard_offsets: tuple[int, ...] = ()
    shard_shape: tuple[int, ...] = ()
    owner_ranks: tuple[int, ...] = ()
    version: int = 0
    optimizer_slot_for: str | None = None

    @property
    def byte_size_estimate(self) -> int:
        numel = reduce(mul, self.shard_shape, 1) if self.shard_shape else 0
        return int(numel * _dtype_size_bytes(self.dtype))

    def interval(self, dim: int = 0) -> tuple[int, int]:
        if not self.shard_offsets or not self.shard_shape:
            return (0, self.global_shape[dim] if self.global_shape else 0)
        start = int(self.shard_offsets[dim])
        return start, start + int(self.shard_shape[dim])

    def as_dict(self) -> dict[str, Any]:
        return {
            "logical_tensor_id": self.logical_tensor_id,
            "region_id": self.region_id,
            "fqn": self.fqn,
            "global_shape": list(self.global_shape),
            "dtype": self.dtype,
            "placement": list(self.placement),
            "mesh_name": self.mesh_name,
            "mesh_axis_names": list(self.mesh_axis_names),
            "mesh_axis_types": list(self.mesh_axis_types),
            "mesh_shape": list(self.mesh_shape),
            "shard_offsets": list(self.shard_offsets),
            "shard_shape": list(self.shard_shape),
            "owner_ranks": list(self.owner_ranks),
            "version": self.version,
            "optimizer_slot_for": self.optimizer_slot_for,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ShardIdentity":
        return cls(
            logical_tensor_id=str(data["logical_tensor_id"]),
            region_id=str(data["region_id"]),
            fqn=data.get("fqn"),
            global_shape=tuple(int(v) for v in data.get("global_shape", ())),
            dtype=data.get("dtype"),
            placement=tuple(str(v) for v in data.get("placement", ())),
            mesh_name=str(data.get("mesh_name", "train")),
            mesh_axis_names=tuple(str(v) for v in data.get("mesh_axis_names", ())),
            mesh_axis_types=tuple(str(v) for v in data.get("mesh_axis_types", ())),
            mesh_shape=tuple(int(v) for v in data.get("mesh_shape", ())),
            shard_offsets=tuple(int(v) for v in data.get("shard_offsets", ())),
            shard_shape=tuple(int(v) for v in data.get("shard_shape", ())),
            owner_ranks=tuple(int(v) for v in data.get("owner_ranks", ())),
            version=int(data.get("version", 0)),
            optimizer_slot_for=data.get("optimizer_slot_for"),
        )


@dataclass(frozen=True)
class ShardTransfer:
    target: ShardIdentity
    sources: tuple[ShardIdentity, ...]
    mode: Literal["local_reuse", "direct_transfer", "bridge_collective", "checkpoint_fallback"]
    overlap_ranges: tuple[tuple[int, int], ...] = ()
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "target": self.target.as_dict(),
            "sources": [source.as_dict() for source in self.sources],
            "mode": self.mode,
            "overlap_ranges": [list(item) for item in self.overlap_ranges],
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ShardTransferPlan:
    source_epoch: int
    target_epoch: int
    transfers: tuple[ShardTransfer, ...] = ()
    fallback_required: bool = False

    @property
    def modes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(item.mode for item in self.transfers))

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_epoch": self.source_epoch,
            "target_epoch": self.target_epoch,
            "fallback_required": self.fallback_required,
            "modes": list(self.modes),
            "transfers": [item.as_dict() for item in self.transfers],
        }


@dataclass(frozen=True)
class ShardMap:
    epoch: int
    shards: tuple[ShardIdentity, ...] = ()

    def for_region(self, region_id: RegionId) -> tuple[ShardIdentity, ...]:
        return tuple(item for item in self.shards if item.region_id == region_id)

    def target_regions(self) -> tuple[RegionId, ...]:
        return tuple(dict.fromkeys(item.region_id for item in self.shards))

    def as_dict(self) -> dict[str, Any]:
        return {"epoch": self.epoch, "shards": [item.as_dict() for item in self.shards]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ShardMap":
        return cls(
            epoch=int(data.get("epoch", 0)),
            shards=tuple(ShardIdentity.from_dict(item) for item in data.get("shards", ())),
        )

    def plan_transfer_to(
        self,
        target: "ShardMap",
        *,
        failed_ranks: set[int] | frozenset[int] = frozenset(),
        checkpoint_available: bool = False,
    ) -> ShardTransferPlan:
        failed = set(failed_ranks)
        transfers: list[ShardTransfer] = []
        fallback_required = False
        for target_shard in target.shards:
            candidates = tuple(
                source
                for source in self.for_region(target_shard.region_id)
                if _interval_overlap(source.interval(), target_shard.interval()) is not None
            )
            live = tuple(
                source
                for source in candidates
                if any(rank not in failed for rank in source.owner_ranks)
            )
            overlaps = tuple(
                overlap
                for source in live
                for overlap in (_interval_overlap(source.interval(), target_shard.interval()),)
                if overlap is not None
            )
            if not live:
                fallback_required = True
                transfers.append(
                    ShardTransfer(
                        target=target_shard,
                        sources=candidates,
                        mode="checkpoint_fallback",
                        reason="no surviving source shard owner",
                    )
                )
                continue
            if any(set(source.owner_ranks) & set(target_shard.owner_ranks) - failed for source in live):
                mode: Literal["local_reuse", "direct_transfer", "bridge_collective", "checkpoint_fallback"] = "local_reuse"
            elif len(live) == 1:
                mode = "direct_transfer"
            else:
                mode = "bridge_collective"
            transfers.append(
                ShardTransfer(
                    target=target_shard,
                    sources=live,
                    mode=mode,
                    overlap_ranges=overlaps,
                )
            )
        if fallback_required and not checkpoint_available:
            # Keep the transfer plan explicit. Certification decides whether a
            # checkpoint fallback is legal for the current policy/state.
            pass
        return ShardTransferPlan(
            source_epoch=self.epoch,
            target_epoch=target.epoch,
            transfers=tuple(transfers),
            fallback_required=fallback_required,
        )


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
    backend: str = "nccl"
    purpose: str = "data"
    epoch: int = 0
    creation_order: int = 0
    transport: Literal["auto", "c10d", "torchcomms"] = "auto"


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
    AXIS_LOSS = "axis_loss"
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
    def axis_loss(
        cls,
        axis: str,
        axis_index: int,
        *,
        dp_index: int | None = None,
        subject: DeviceId | str | None = None,
        **payload: Any,
    ) -> "ResourceEvent":
        body = {"axis": axis, "axis_index": int(axis_index), **payload}
        if dp_index is not None:
            body["dp_index"] = int(dp_index)
        event_subject = str(axis_index) if subject is None else subject
        return cls(
            id=f"axis_loss:{axis}:{axis_index}:dp:{dp_index}",
            kind=EventKind.AXIS_LOSS,
            subject=event_subject,
            payload=body,
        )

    @classmethod
    def degrade(cls, device_id: DeviceId, alpha: float, **payload: Any) -> "ResourceEvent":
        body = {"alpha": float(alpha), **payload}
        return cls(id=f"degrade:{device_id}", kind=EventKind.DEGRADE, subject=device_id, payload=body)

    @classmethod
    def preempt(
        cls,
        device_id: DeviceId,
        deadline_ms: float,
        *,
        observed_at: float | None = None,
        **payload: Any,
    ) -> "ResourceEvent":
        """A scheduler-driven preempt with a deadline.

        ``deadline_ms`` is the wall-clock window the scheduler has left
        the rank before reclaiming it. The canonicalizer in
        ``fluidft.planner.solver`` rewrites elapsed preempts to ``loss``
        and stamps still-future ones with ``effective_deadline_ms`` so
        realizations can prefer reshapes that finish in time.
        """

        import time

        if observed_at is None:
            observed_at = time.time()
        body = {"deadline_ms": float(deadline_ms), "observed_at": float(observed_at), **payload}
        return cls(
            id=f"preempt:{device_id}",
            kind=EventKind.PREEMPT,
            subject=device_id,
            observed_at=float(observed_at),
            payload=body,
        )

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
    shard_maps: dict[RegionId, ShardMap] = field(default_factory=dict)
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

    @property
    def replicas(self) -> dict[str, ReplicaLayout]:
        """Active replica layouts; lazily derived from the mesh if not set."""
        if self.organization.replicas:
            return self.organization.replicas
        return derive_uniform_replicas(self.mesh)

    def replica_for_rank(self, rank: int) -> ReplicaLayout | None:
        for layout in self.replicas.values():
            if rank in layout.ranks:
                return layout
        return None

    def mark_events(self, events: tuple[ResourceEvent, ...]) -> "LayoutState":
        devices = dict(self.devices)
        failed: set[str] = set()
        node_failed: set[str] = set()
        degraded: dict[str, float] = {}
        for event in events:
            kind = str(event.kind)
            if kind in {EventKind.LOSS.value, "loss", "EventKind.LOSS"}:
                failed.update(event.subjects)
            elif kind in {EventKind.NODE_LOSS.value, "node_loss", "EventKind.NODE_LOSS"}:
                node_failed.update(event.subjects)
            elif kind in {EventKind.DEGRADE.value, "degrade", "EventKind.DEGRADE"}:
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


def derive_uniform_replicas(mesh: MeshSpec) -> dict[str, ReplicaLayout]:
    """Derive uniform per-replica layouts from a homogeneous DP×TP mesh."""
    if "dp" not in mesh.axis_names:
        return {}
    if "tp" not in mesh.axis_names:
        # treat each DP entry as a replica with TP=1
        dp_index = mesh.axis_names.index("dp")
        dp_size = mesh.shape[dp_index]
        out: dict[str, ReplicaLayout] = {}
        for dp_value in range(dp_size):
            replica_id = f"R{dp_value}"
            ranks = tuple(int(d) for d in mesh.device_ids if str(d).isdigit())
            ranks = tuple(r for r in ranks if r // 1 == dp_value) if dp_size > 1 else ranks
            out[replica_id] = ReplicaLayout(
                replica_id=replica_id,
                tp_degree=1,
                ranks=ranks,
                tp_group_id=f"tp:R{dp_value}",
            )
        return out
    dp_index = mesh.axis_names.index("dp")
    tp_index = mesh.axis_names.index("tp")
    dp_size = mesh.shape[dp_index]
    tp_size = mesh.shape[tp_index]
    coords: dict[str, tuple[int, ...]] = {}
    shape = mesh.shape
    for linear_index, device_id in enumerate(mesh.device_ids):
        remaining = linear_index
        rev: list[int] = []
        for size in reversed(shape):
            rev.append(remaining % size)
            remaining //= size
        coords[str(device_id)] = tuple(reversed(rev))
    out: dict[str, ReplicaLayout] = {}
    for dp_value in range(dp_size):
        ranks = tuple(
            int(device_id)
            for device_id, coord in sorted(coords.items(), key=lambda x: x[1])
            if coord[dp_index] == dp_value and str(device_id).isdigit()
        )
        replica_id = f"R{dp_value}"
        out[replica_id] = ReplicaLayout(
            replica_id=replica_id,
            tp_degree=int(tp_size),
            ranks=ranks,
            tp_group_id=f"tp:R{dp_value}",
        )
    _ = tp_index  # keep linter happy
    return out


def _interval_overlap(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int] | None:
    start = max(int(a[0]), int(b[0]))
    end = min(int(a[1]), int(b[1]))
    if start >= end:
        return None
    return start, end


def _dtype_size_bytes(dtype: str | None) -> int:
    if not dtype:
        return 4
    value = str(dtype).lower()
    if any(token in value for token in ("float64", "double", "int64", "long")):
        return 8
    if any(token in value for token in ("float16", "bfloat16", "half", "int16", "short")):
        return 2
    if any(token in value for token in ("int8", "uint8", "bool")):
        return 1
    return 4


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
    "ReplicaLayout",
    "ReplicaStatus",
    "RegionId",
    "RegionKind",
    "ResourceEvent",
    "ShardIdentity",
    "ShardMap",
    "ShardTransfer",
    "ShardTransferPlan",
    "SourceTable",
    "Shard",
    "StateRegion",
    "StorageRef",
    "TopologyGraph",
    "UnitId",
    "derive_uniform_replicas",
    "simple_dp_state",
]
