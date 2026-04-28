"""Runtime state model for the Fluid recovery-layout compiler.

The older ``fluidft.compute`` layer models a static training state and legal
transitions over it.  This module adds the richer runtime state the recovery
compiler needs: resource events, logical state regions, recovery sources, and
the current boundary/epoch metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Literal, Mapping, Sequence

from fluidft.compute.objects import Device, DeviceState, Layout, TypedDeviceMesh
from fluidft.compute.parallelism import ParallelismSpec
from fluidft.compute.state import TrainingState


FaultKind = Literal["loss", "node_loss", "preempt", "degrade", "join"]
RegionKind = Literal[
    "params",
    "optimizer",
    "scheduler",
    "rng",
    "sampler",
    "activation",
    "kv_cache",
    "custom",
]
SourceKind = Literal[
    "live_device_memory",
    "peer_replica",
    "dp_peer",
    "cpu_mirror",
    "local_ssd",
    "checkpoint",
    "recompute_boundary",
    "erasure_code",
]


@dataclass(frozen=True)
class FaultEvent:
    """Canonical resource-change event consumed by ``RecoverySolver``."""

    kind: FaultKind
    device_ids: tuple[int, ...] = ()
    node_ids: tuple[int, ...] = ()
    alpha: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def loss(cls, *device_ids: int, **metadata: Any) -> "FaultEvent":
        return cls(kind="loss", device_ids=tuple(int(d) for d in device_ids), metadata=metadata)

    @classmethod
    def node_loss(cls, *node_ids: int, **metadata: Any) -> "FaultEvent":
        return cls(kind="node_loss", node_ids=tuple(int(n) for n in node_ids), metadata=metadata)

    @classmethod
    def preempt(cls, *device_ids: int, **metadata: Any) -> "FaultEvent":
        return cls(kind="preempt", device_ids=tuple(int(d) for d in device_ids), metadata=metadata)

    @classmethod
    def degrade(cls, device_id: int, alpha: float, **metadata: Any) -> "FaultEvent":
        return cls(kind="degrade", device_ids=(int(device_id),), alpha=float(alpha), metadata=metadata)

    @classmethod
    def join(cls, *device_ids: int, **metadata: Any) -> "FaultEvent":
        return cls(kind="join", device_ids=tuple(int(d) for d in device_ids), metadata=metadata)


@dataclass(frozen=True)
class FaultBatch:
    """A finite batch of faults/joins/degradations to solve together."""

    events: tuple[FaultEvent, ...]

    @classmethod
    def of(cls, *events: FaultEvent | Sequence[FaultEvent]) -> "FaultBatch":
        flattened: list[FaultEvent] = []
        for event in events:
            if isinstance(event, FaultEvent):
                flattened.append(event)
            else:
                flattened.extend(event)
        return cls(events=tuple(flattened))

    @property
    def device_ids(self) -> tuple[int, ...]:
        seen: list[int] = []
        for event in self.events:
            for device_id in event.device_ids:
                if device_id not in seen:
                    seen.append(device_id)
        return tuple(seen)

    @property
    def node_ids(self) -> tuple[int, ...]:
        seen: list[int] = []
        for event in self.events:
            for node_id in event.node_ids:
                if node_id not in seen:
                    seen.append(node_id)
        return tuple(seen)

    def kinds(self) -> tuple[FaultKind, ...]:
        return tuple(event.kind for event in self.events)


@dataclass(frozen=True)
class SourceRef:
    """A source from which a logical state region can be reconstructed."""

    kind: SourceKind
    uri: str | None = None
    rank: int | None = None
    epoch: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StateRegion:
    """Logical unit of training state tracked by the compiler."""

    name: str
    kind: RegionKind
    critical: bool = True
    sources: tuple[SourceRef, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def has_source(self, *kinds: SourceKind | str) -> bool:
        wanted = set(str(k) for k in kinds)
        return any(source.kind in wanted for source in self.sources)


@dataclass(frozen=True)
class ProcessGroupSpec:
    """Declarative process-group description for certificates and executors."""

    name: str
    ranks: tuple[int, ...]
    backend: str = "nccl"
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RuntimeState:
    """Full state supplied to the recovery-layout compiler."""

    training: TrainingState
    parallelism: ParallelismSpec | None = None
    regions: tuple[StateRegion, ...] = ()
    process_groups: tuple[ProcessGroupSpec, ...] = ()
    boundary_id: str = "optimizer_step"
    epoch: int = 0
    computation: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def devices(self) -> list[Device]:
        return self.training.devices

    @property
    def mesh(self) -> TypedDeviceMesh:
        return self.training.mesh

    @property
    def layout(self) -> Layout:
        return self.training.layout

    def with_training(self, training: TrainingState, *, epoch_delta: int = 1) -> "RuntimeState":
        return replace(self, training=training, epoch=self.epoch + epoch_delta)

    def failed_device_ids(self, faults: FaultBatch) -> tuple[int, ...]:
        ids = set(faults.device_ids)
        if faults.node_ids:
            node_ids = set(faults.node_ids)
            ids.update(d.id for d in self.devices if d.node_id in node_ids)
        return tuple(sorted(ids))

    def mark_faults(self, faults: FaultBatch) -> "RuntimeState":
        """Return a copy whose global device records reflect the fault batch."""

        failed = set(self.failed_device_ids(faults))
        degraded = {
            event.device_ids[0]: event.alpha
            for event in faults.events
            if event.kind == "degrade" and event.device_ids and event.alpha is not None
        }
        joined = set(
            device_id
            for event in faults.events
            if event.kind == "join"
            for device_id in event.device_ids
        )

        devices: list[Device] = []
        for device in self.training.devices:
            if device.id in failed:
                devices.append(replace(device, state=DeviceState.FAILED, degradation=0.0))
            elif device.id in degraded:
                devices.append(
                    replace(
                        device,
                        state=DeviceState.DEGRADED,
                        degradation=float(degraded[device.id]),
                    )
                )
            elif device.id in joined and device.state is DeviceState.SPARE:
                devices.append(replace(device, state=DeviceState.SPARE))
            else:
                devices.append(device)

        training = TrainingState(
            devices=devices,
            mesh=self.training.mesh,
            tensors=list(self.training.tensors),
            layout=self.training.layout,
            optimizer_state=dict(self.training.optimizer_state),
            micro_batch_size=self.training.micro_batch_size,
            layer_mem_bytes=self.training.layer_mem_bytes,
            computation_graph=self.training.computation_graph,
        )
        return replace(self, training=training)


def region(
    name: str,
    kind: RegionKind,
    *,
    critical: bool = True,
    sources: Sequence[SourceRef] = (),
    **metadata: Any,
) -> StateRegion:
    return StateRegion(
        name=name,
        kind=kind,
        critical=critical,
        sources=tuple(sources),
        metadata=metadata,
    )


def source(kind: SourceKind, **kwargs: Any) -> SourceRef:
    return SourceRef(kind=kind, **kwargs)


__all__ = [
    "FaultBatch",
    "FaultEvent",
    "FaultKind",
    "ProcessGroupSpec",
    "RegionKind",
    "RuntimeState",
    "SourceKind",
    "SourceRef",
    "StateRegion",
    "region",
    "source",
]
