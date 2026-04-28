"""Core objects: Device, DeviceSet, Tensor, Placement, TypedDeviceMesh, Layout.

Maps to grammar §2 (Objects). Where a stock PyTorch primitive exists (DTensor
placements, init_device_mesh), we wrap it; where one does not (axis types, work
weights, fault state on devices), we add new structure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Literal, Optional, Union

if TYPE_CHECKING:
    from fluidft.compute.axes.base import AxisType

# -----------------------------------------------------------------------------
# Devices and topology (grammar §2.1)
# -----------------------------------------------------------------------------


class DeviceState(Enum):
    """Device fault state. Matches grammar Definition 2.1."""

    ACTIVE = "active"
    DEGRADED = "degraded"
    FAILED = "failed"
    SPARE = "spare"


@dataclass(frozen=True)
class Device:
    """A device in the cluster.

    Corresponds to grammar Definition 2.1: d = (id, type, mem, flops, state, node_id).
    The `degradation` field carries alpha when state is DEGRADED; ignored otherwise.
    """

    id: int
    type: str
    mem: float
    flops: float
    node_id: int
    state: DeviceState = DeviceState.ACTIVE
    degradation: float = 1.0

    def alpha(self) -> float:
        """Throughput multiplier in [0, 1]. 1.0 if active, observed alpha if degraded, 0 if failed."""
        if self.state is DeviceState.ACTIVE:
            return 1.0
        if self.state is DeviceState.DEGRADED:
            return float(self.degradation)
        return 0.0

    def is_live(self) -> bool:
        return self.state in (DeviceState.ACTIVE, DeviceState.DEGRADED)


LinkKind = Literal["NVLink", "IB", "Ethernet", "None"]


@dataclass(frozen=True)
class Link:
    kind: LinkKind
    bw: float = 0.0  # GB/s, 0 means unknown / no link


@dataclass
class DeviceSet:
    """A device set with a topology function (grammar Definition 2.2).

    `topology` maps (a.id, b.id) -> Link. Missing pairs are treated as Link("None").
    `node_of` maps device id -> node id; defaults to the device's own node_id field.
    """

    devices: list[Device]
    topology: dict[tuple[int, int], Link] = field(default_factory=dict)

    def by_id(self, device_id: int) -> Device:
        for d in self.devices:
            if d.id == device_id:
                return d
        raise KeyError(f"no device with id {device_id}")

    def link(self, a: Device, b: Device) -> Link:
        return self.topology.get((a.id, b.id), Link("None"))

    def node_of(self, d: Device) -> int:
        return d.node_id

    def live(self) -> list[Device]:
        return [d for d in self.devices if d.is_live()]

    def spares(self) -> list[Device]:
        return [d for d in self.devices if d.state is DeviceState.SPARE]


# -----------------------------------------------------------------------------
# Placements (grammar §2.3)
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Shard:
    """`Shard(dim)` placement, mirrors torch.distributed.tensor.Shard."""

    dim: int


@dataclass(frozen=True)
class Replicate:
    """`Replicate` placement, mirrors torch.distributed.tensor.Replicate."""


@dataclass(frozen=True)
class Partial:
    """`Partial(op)` placement, mirrors torch.distributed.tensor.Partial."""

    op: Literal["sum", "avg"] = "sum"


Placement = Union[Shard, Replicate, Partial]


# -----------------------------------------------------------------------------
# Tensors (grammar §2.3)
# -----------------------------------------------------------------------------


TensorRole = Literal["parameter", "buffer", "activation"]


@dataclass(frozen=True)
class TensorMeta:
    """Logical metadata for a tensor in the layout.

    Corresponds to grammar Definition 2.6. Note: this is metadata only, not the
    actual storage; the storage is held by PyTorch DTensors / regular tensors
    elsewhere. The fqn is the implementation key (`layers.0.attn.qkv.weight`).
    """

    fqn: str
    shape: tuple[int, ...]
    dtype: str  # textual ("float32", "bf16", ...) for serializability
    role: TensorRole = "parameter"

    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n


# -----------------------------------------------------------------------------
# Typed device mesh (grammar §2.2)
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Axis:
    """A typed axis (grammar Definition 2.3-extended)."""

    name: str
    size: int
    type: "AxisType"


# Mesh shape modes (grammar Definition 2.4: Device Mesh, Definition 2.5: Rectangular,
# Definition 2.6: Heterogeneous).
ShapeMode = Literal["rectangular", "heterogeneous"]


@dataclass
class Subgroup:
    """One rectangular sub-mesh within a heterogeneous (or piecewise-rectangular) mesh.

    Corresponds to one entry of the ``subgroups`` list in grammar Definition 2.6
    (Heterogeneous Mesh). Each subgroup carries its own device set and its own
    per-axis sizes; a heterogeneous mesh's ``HDim`` is the axis along which the
    subgroups differ in size, and ``HSize`` is the count of subgroups.

    A subgroup is itself a rectangular mesh: ``len(devices) == prod(axis_sizes)``.
    """

    devices: list[Device]
    axis_sizes: dict[str, int]  # axis_name -> size *within this subgroup*
    # Optional positional anchor in the parent mesh (the (axis, position) of the
    # subgroup's representative slice on the non-HDim axes). Used by the
    # cross-mesh aggregation hook to identify which subgroup a rank belongs to.
    anchor: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        prod = 1
        for s in self.axis_sizes.values():
            prod *= s
        if prod != len(self.devices):
            raise ValueError(
                f"subgroup shape product {prod} does not match device count "
                f"{len(self.devices)} (axis_sizes={self.axis_sizes})"
            )


@dataclass
class TypedDeviceMesh:
    """A typed device mesh.

    Corresponds to grammar Definition 2.4 (Device Mesh) augmented with per-axis
    types from §2.2. Wraps ``torch.distributed.DeviceMesh`` when a PyTorch process
    group exists; otherwise lives purely as metadata (which is what most of the
    grammar machinery operates on).

    A mesh has a ``shape_mode``:

    - ``"rectangular"`` (Definition 2.5): every axis has a uniform size across
      all positions; ``len(devices) == prod(a.size for a in axes)``. This is a
      direct map to ``init_device_mesh("cuda", shape, mesh_dim_names)``.
    - ``"heterogeneous"`` (Definition 2.6): subgroups along the heterogeneous
      dimension may have different sizes. The ``axes`` field then carries the
      *outer* axis sizes (in particular, the count along the heterogeneous
      dimension), and ``subgroups`` holds the per-subgroup size information.
      Each subgroup is itself rectangular and may be lowered to its own
      PyTorch ``DeviceMesh`` for stock-API operations.

    Construction may be done from raw shape (no PyTorch dependency) or via
    ``init_typed_mesh`` (creates the underlying DeviceMesh and process groups).
    """

    devices: list[Device]
    axes: list[Axis]
    shape_mode: ShapeMode = "rectangular"
    subgroups: list[Subgroup] = field(default_factory=list)
    # The axis along which subgroups vary in size (only meaningful when
    # shape_mode == "heterogeneous"). Equivalent to grammar's ``HDim``.
    hetero_axis: Optional[str] = None
    # Optional: the underlying torch.distributed.DeviceMesh, when initialized.
    # Kept as Any to avoid requiring torch at import time.
    _torch_mesh: object = None
    # Optional: per-subgroup torch DeviceMeshes, one per entry of ``subgroups``,
    # for the heterogeneous case. Each is a stock rectangular DeviceMesh.
    _subgroup_torch_meshes: list = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.shape_mode == "rectangular":
            prod = 1
            for a in self.axes:
                prod *= a.size
            if prod != len(self.devices):
                raise ValueError(
                    f"rectangular mesh shape product {prod} does not match "
                    f"device count {len(self.devices)}"
                )
            if self.subgroups:
                raise ValueError(
                    "rectangular mesh must not carry subgroups; "
                    "use shape_mode='heterogeneous' instead"
                )
        elif self.shape_mode == "heterogeneous":
            if not self.subgroups:
                raise ValueError(
                    "heterogeneous mesh requires a non-empty subgroups list"
                )
            if self.hetero_axis is None:
                raise ValueError(
                    "heterogeneous mesh requires hetero_axis (the HDim)"
                )
            # The flat device list must equal the union of the subgroup devices.
            flat_ids = sorted(d.id for d in self.devices)
            sub_ids = sorted(d.id for sg in self.subgroups for d in sg.devices)
            if flat_ids != sub_ids:
                raise ValueError(
                    "heterogeneous mesh: subgroup devices do not match the "
                    "mesh-level device list"
                )
            if self.hetero_axis not in {a.name for a in self.axes}:
                raise ValueError(
                    f"hetero_axis {self.hetero_axis!r} is not in axes "
                    f"{[a.name for a in self.axes]}"
                )
        else:
            raise ValueError(f"unknown shape_mode {self.shape_mode!r}")

    @property
    def is_rectangular(self) -> bool:
        return self.shape_mode == "rectangular"

    @property
    def is_heterogeneous(self) -> bool:
        return self.shape_mode == "heterogeneous"

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(a.size for a in self.axes)

    @property
    def axis_names(self) -> tuple[str, ...]:
        return tuple(a.name for a in self.axes)

    def axis(self, name: str) -> Axis:
        for a in self.axes:
            if a.name == name:
                return a
        raise KeyError(f"no axis named {name!r}")

    def position(self, device: Device, axis_name: str) -> int:
        """Index of `device` along axis `axis_name` (grammar Definition 2.8)."""
        idx = self.devices.index(device)
        # Devices are laid out in row-major order: shape (a0, a1, ..., ak-1)
        # and stride[i] = prod(shape[i+1:]).
        for i, a in enumerate(self.axes):
            stride = 1
            for j in range(i + 1, len(self.axes)):
                stride *= self.axes[j].size
            if a.name == axis_name:
                return (idx // stride) % a.size
        raise KeyError(f"no axis named {axis_name!r}")

    def unit(self, axis_name: str, position: int) -> list[Device]:
        """Structural unit at the given axis/position (grammar Definition 2.8).

        Returns all devices whose index along `axis_name` equals `position`.
        Size = prod(other axes' sizes).
        """
        return [d for d in self.devices if self.position(d, axis_name) == position]

    def unit_size(self, axis_name: str) -> int:
        """How many devices form one structural unit along `axis_name`.

        For the axis-type's `unit_size(M, a)` operation. Equals prod(other axes).
        """
        size = 1
        for a in self.axes:
            if a.name != axis_name:
                size *= a.size
        return size

    def without_position(self, axis_name: str, position: int) -> "TypedDeviceMesh":
        """Return a derived mesh with the unit at (axis, position) removed.

        Used by `DropUnit` and the Replicated branch of `Shrink`. The resulting
        mesh has the same axes except `axis_name`'s size decreases by 1, and
        the devices at the removed position are excluded. Devices in surviving
        positions retain their identity (state, id, mem, ...).
        """
        ax = self.axis(axis_name)
        if not (0 <= position < ax.size):
            raise ValueError(f"position {position} out of range [0,{ax.size})")
        if ax.size <= 1:
            raise ValueError(
                f"cannot remove a position from axis {axis_name!r} of size 1"
            )
        # Devices at this position form one structural unit; drop them.
        survivors = [d for d in self.devices if self.position(d, axis_name) != position]
        new_axes = [
            Axis(name=a.name, size=(a.size - 1 if a.name == axis_name else a.size), type=a.type)
            for a in self.axes
        ]
        return TypedDeviceMesh(devices=survivors, axes=new_axes)

    def with_appended_unit(
        self, axis_name: str, new_devices: list[Device]
    ) -> "TypedDeviceMesh":
        """Return a derived mesh with one new unit appended along `axis_name`.

        `new_devices` must contain exactly `unit_size(axis_name)` devices, in
        row-major order matching the existing mesh's other-axes layout. The
        new axis size is `axis.size + 1`.
        """
        expected = self.unit_size(axis_name)
        if len(new_devices) != expected:
            raise ValueError(
                f"need {expected} new devices for axis {axis_name!r}, got {len(new_devices)}"
            )
        # Construct device list for the new mesh in row-major order. Easiest
        # case: the axis is the outermost (slowest-changing). For interior
        # axes we'd need to splice; we support outermost only for now and
        # return an explicit error otherwise (this matches Replicated/DP, the
        # only typical Grow target in P2).
        if self.axes[0].name != axis_name:
            raise NotImplementedError(
                "with_appended_unit currently supports only the outermost axis"
            )
        new_dev_list = list(self.devices) + list(new_devices)
        new_axes = [
            Axis(name=a.name, size=(a.size + 1 if a.name == axis_name else a.size), type=a.type)
            for a in self.axes
        ]
        return TypedDeviceMesh(devices=new_dev_list, axes=new_axes)

    def with_swapped_device(self, failed_id: int, replacement: Device) -> "TypedDeviceMesh":
        """Return a derived mesh in which `failed_id` is replaced by `replacement`.

        Used by `Swap`. Mesh shape is unchanged; the device list has one entry
        substituted at the same row-major index. Placements need not change.
        """
        new_devices = []
        found = False
        for d in self.devices:
            if d.id == failed_id:
                new_devices.append(replacement)
                found = True
            else:
                new_devices.append(d)
        if not found:
            raise KeyError(f"failed device id {failed_id} not in mesh")
        return TypedDeviceMesh(devices=new_devices, axes=list(self.axes))


# -----------------------------------------------------------------------------
# Layout (grammar §2.4)
# -----------------------------------------------------------------------------


@dataclass
class Layout:
    """Layout binding tensors to a typed mesh (grammar Definition 2.9).

    pi: (tensor_fqn, axis_name) -> Placement
    omega: device_id -> work weight (default 1.0 for uniform aggregation)

    The work weight is the mechanism for non-uniform gradient aggregation
    (omega aggregation rule from §2.4): bar_g = sum(omega_i * g_i) / sum(omega_i).
    """

    mesh: TypedDeviceMesh
    pi: dict[tuple[str, str], Placement] = field(default_factory=dict)
    omega: dict[int, float] = field(default_factory=dict)
    # stage_assignment: axis_name -> list of length num_layers where entry i
    # is the stage id of layer i. Only populated for Staged axes.
    stage_assignment: dict[str, list[int]] = field(default_factory=dict)

    def placement(self, tensor_fqn: str, axis_name: str) -> Placement:
        return self.pi.get((tensor_fqn, axis_name), Replicate())

    def set_placement(
        self, tensor_fqn: str, axis_name: str, placement: Placement
    ) -> None:
        self.pi[(tensor_fqn, axis_name)] = placement

    def work_weight(self, device_id: int) -> float:
        return self.omega.get(device_id, 1.0)

    def set_work_weight(self, device_id: int, weight: float) -> None:
        if weight < 0.0:
            raise ValueError(f"work weight must be non-negative, got {weight}")
        self.omega[device_id] = weight

    def layer_assignment(self, axis_name: str) -> list[int]:
        """Return the layer-to-stage assignment for a Staged axis.

        Returns an empty list if no assignment was registered for this axis.
        """
        return list(self.stage_assignment.get(axis_name, []))

    def set_layer_assignment(self, axis_name: str, assignment: list[int]) -> None:
        self.stage_assignment[axis_name] = list(assignment)

    def shallow_copy(self) -> "Layout":
        return Layout(
            mesh=self.mesh,
            pi=dict(self.pi),
            omega=dict(self.omega),
            stage_assignment={k: list(v) for k, v in self.stage_assignment.items()},
        )


# -----------------------------------------------------------------------------
# Transition Scope (grammar Definition 2.10)
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Scope:
    """Transition scope (grammar Definition 2.10).

    Specifies which groups along the affected axis participate in a transition.
    A scope is parameterized by a ``kind`` and (for ``"scoped"``) a set of
    positions on the *other* axes:

    - ``"cohort"``: the full cross-product of positions on the other axes; all
      groups along the affected axis change uniformly. Always preserves
      rectangularity.
    - ``"local"``: only the group containing the failed device's projected
      position on the other axes. May produce a heterogeneous mesh.
    - ``"scoped"``: a planner- or user-specified subset of other-axis
      positions (``positions[axis_name] -> [position, ...]``); produces a
      piecewise rectangular mesh with two rectangular sub-meshes (the scoped
      and complementary sub-meshes).
    """

    kind: Literal["cohort", "local", "scoped"] = "cohort"
    # For kind == "scoped": maps other-axis name -> list of allowed positions.
    # For kind == "local": single-element lists carrying the failed device's
    # projected position. For kind == "cohort": empty (the full cross-product
    # is implicit).
    positions: tuple[tuple[str, tuple[int, ...]], ...] = ()

    def is_cohort(self) -> bool:
        return self.kind == "cohort"

    def positions_dict(self) -> dict[str, tuple[int, ...]]:
        return {k: v for k, v in self.positions}


COHORT = Scope(kind="cohort")


def Local(other_positions: dict[str, int]) -> Scope:
    """Build a Local scope (a single point on the other axes).

    ``other_positions`` is the projection of the failed device's mesh position
    onto the axes other than the one being transitioned. Returns a fresh
    ``Scope`` with ``kind="local"``.
    """
    return Scope(
        kind="local",
        positions=tuple((k, (int(v),)) for k, v in sorted(other_positions.items())),
    )


def Scoped(positions: dict[str, list[int]]) -> Scope:
    """Build a Scoped(S) scope from per-axis position lists."""
    norm = tuple(
        (k, tuple(int(p) for p in v)) for k, v in sorted(positions.items())
    )
    return Scope(kind="scoped", positions=norm)


__all__ = [
    "Device",
    "DeviceSet",
    "DeviceState",
    "Link",
    "LinkKind",
    "Shard",
    "Replicate",
    "Partial",
    "Placement",
    "TensorMeta",
    "TensorRole",
    "Axis",
    "TypedDeviceMesh",
    "Subgroup",
    "ShapeMode",
    "Layout",
    "Scope",
    "COHORT",
    "Local",
    "Scoped",
]
