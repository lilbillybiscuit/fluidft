"""Shared mesh-construction helpers for ``shrink_mesh`` / ``grow_mesh``.

These factor out the pure-mesh transformations that the three concrete axis
types (``Replicated``, ``Sharded``, ``Staged``) all need. They handle the
Cohort case (rectangular ``in`` -> rectangular ``out``) and the
Local / Scoped cases (rectangular ``in`` -> heterogeneous ``out``).

Cohort path
-----------
Drops the highest ``k - k'`` positions along ``axis_name`` (Cohort is uniform,
so the choice of position is purely a layout convention), or appends
``len(new_devices) / unit_size`` units at the end. Other axes are unchanged.

Local / Scoped path
-------------------
Builds a heterogeneous mesh (``shape_mode == "heterogeneous"``) whose
subgroups partition the device set: the affected subgroup carries the new
local size on ``axis_name`` while all unaffected subgroups keep the old
size. The grammar uses this to model TP=4-in-one-replica / TP=8-in-another
configurations (Definition 2.6 and the Remark on "Implementation scope").
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from fluidft.compute.objects import Axis, Subgroup, TypedDeviceMesh

if TYPE_CHECKING:
    from fluidft.compute.objects import Device, Scope


def shrink_mesh_cohort(
    mesh: TypedDeviceMesh,
    axis_name: str,
    k_prime: int,
) -> TypedDeviceMesh:
    """Cohort shrink: rectangular -> rectangular.

    Drops the highest ``axis.size - k_prime`` positions along ``axis_name``.
    All other axes are unchanged. Surviving devices retain their identity.
    """
    if not mesh.is_rectangular:
        raise NotImplementedError(
            "shrink_mesh_cohort on a heterogeneous mesh is not yet implemented; "
            "the planner currently restricts to Cohort transitions on rectangular meshes"
        )
    axis = mesh.axis(axis_name)
    if not (1 <= k_prime < axis.size):
        raise ValueError(
            f"shrink_mesh_cohort: k_prime={k_prime} out of (0, {axis.size})"
        )
    cur = mesh
    for _ in range(axis.size - k_prime):
        # Always drop the highest position; consistent with the existing
        # Replicated-axis convention used by Shrink.apply.
        last = cur.axis(axis_name).size - 1
        cur = cur.without_position(axis_name, last)
    return cur


def grow_mesh_cohort(
    mesh: TypedDeviceMesh,
    axis_name: str,
    new_devices: list["Device"],
) -> TypedDeviceMesh:
    """Cohort grow: rectangular -> rectangular. Append units at the end."""
    if not mesh.is_rectangular:
        raise NotImplementedError(
            "grow_mesh_cohort on a heterogeneous mesh is not yet implemented"
        )
    unit = mesh.unit_size(axis_name)
    if len(new_devices) % unit != 0:
        raise ValueError(
            f"grow_mesh_cohort: |D_new|={len(new_devices)} is not a multiple "
            f"of unit_size({axis_name})={unit}"
        )
    added = len(new_devices) // unit
    cur = mesh
    for i in range(added):
        cur = cur.with_appended_unit(axis_name, new_devices[i * unit : (i + 1) * unit])
    return cur


def shrink_mesh_scoped(
    mesh: TypedDeviceMesh,
    axis_name: str,
    k_prime: int,
    scope: "Scope",
) -> TypedDeviceMesh:
    """Local / Scoped shrink: rectangular -> heterogeneous.

    Builds two subgroups:

    - **Affected**: the slice selected by ``scope.positions`` on the other
      axes, with ``axis_name`` shrunk to ``k_prime``.
    - **Complement**: every other other-axis position, with ``axis_name`` at
      its original size.

    The affected subgroup drops the highest ``k - k_prime`` positions along
    ``axis_name`` within its slice (consistent with the Cohort convention).
    The result mesh has ``shape_mode == "heterogeneous"`` and ``hetero_axis ==
    axis_name``.
    """
    from fluidft.compute.objects import Scope as _Scope  # avoid cycle for isinstance

    if not isinstance(scope, _Scope):
        raise TypeError(f"scope must be a Scope, got {type(scope).__name__}")
    if scope.is_cohort():
        return shrink_mesh_cohort(mesh, axis_name, k_prime)
    if not mesh.is_rectangular:
        raise NotImplementedError(
            "scoped shrink on an already-heterogeneous mesh is not yet supported"
        )

    axis = mesh.axis(axis_name)
    if not (1 <= k_prime < axis.size):
        raise ValueError(
            f"shrink_mesh_scoped: k_prime={k_prime} out of (0, {axis.size})"
        )

    other_axes = [a.name for a in mesh.axes if a.name != axis_name]
    pos = scope.positions_dict()
    # Default missing other-axis selectors to "all positions".
    selected: dict[str, list[int]] = {}
    for a in other_axes:
        if a in pos:
            selected[a] = list(pos[a])
        else:
            selected[a] = list(range(mesh.axis(a).size))

    # Partition devices into affected vs complement. A device is affected iff
    # its position on every other axis lies in `selected[a]`.
    def _is_affected(d) -> bool:
        for a in other_axes:
            if mesh.position(d, a) not in selected[a]:
                return False
        return True

    affected_devs = [d for d in mesh.devices if _is_affected(d)]
    complement_devs = [d for d in mesh.devices if not _is_affected(d)]

    # Within the affected slice, drop the highest (k - k') positions on
    # axis_name. Surviving affected devices are those whose axis_name position
    # is in [0, k_prime).
    affected_kept = [
        d for d in affected_devs if mesh.position(d, axis_name) < k_prime
    ]

    # Affected subgroup axis_sizes: every other axis takes the size of its
    # selected slice; axis_name takes k_prime.
    affected_sizes: dict[str, int] = {axis_name: k_prime}
    for a in other_axes:
        affected_sizes[a] = len(selected[a])

    # Complement subgroup axis_sizes: every other axis takes (mesh.size - selected),
    # axis_name keeps its original size.
    complement_sizes: dict[str, int] = {axis_name: axis.size}
    for a in other_axes:
        complement_sizes[a] = mesh.axis(a).size - len(selected[a])

    subgroups: list[Subgroup] = []
    if affected_kept:
        subgroups.append(
            Subgroup(
                devices=affected_kept,
                axis_sizes=affected_sizes,
                anchor={a: selected[a][0] for a in other_axes if selected[a]},
            )
        )
    if complement_devs:
        subgroups.append(
            Subgroup(
                devices=complement_devs,
                axis_sizes=complement_sizes,
            )
        )

    new_devices = [d for d in mesh.devices if d in affected_kept or d in complement_devs]
    # Outer axes for the heterogeneous mesh keep names + types but their
    # ``size`` becomes the maximum subgroup-local size on that axis (a
    # conservative upper bound used by the rectangular form of C1).
    new_axes = [
        Axis(
            name=a.name,
            size=max(sg.axis_sizes[a.name] for sg in subgroups),
            type=a.type,
        )
        for a in mesh.axes
    ]
    return TypedDeviceMesh(
        devices=new_devices,
        axes=new_axes,
        shape_mode="heterogeneous",
        subgroups=subgroups,
        hetero_axis=axis_name,
    )


def grow_mesh_scoped(
    mesh: TypedDeviceMesh,
    axis_name: str,
    new_devices: list["Device"],
    scope: "Scope",
) -> TypedDeviceMesh:
    """Local / Scoped grow: rectangular -> heterogeneous.

    Symmetric to :func:`shrink_mesh_scoped`: appends ``new_devices`` to the
    affected subgroup only, leaves the complement unchanged.
    """
    from fluidft.compute.objects import Scope as _Scope

    if not isinstance(scope, _Scope):
        raise TypeError(f"scope must be a Scope, got {type(scope).__name__}")
    if scope.is_cohort():
        return grow_mesh_cohort(mesh, axis_name, new_devices)
    if not mesh.is_rectangular:
        raise NotImplementedError(
            "scoped grow on an already-heterogeneous mesh is not yet supported"
        )

    axis = mesh.axis(axis_name)
    other_axes = [a.name for a in mesh.axes if a.name != axis_name]
    pos = scope.positions_dict()
    selected: dict[str, list[int]] = {}
    for a in other_axes:
        if a in pos:
            selected[a] = list(pos[a])
        else:
            selected[a] = list(range(mesh.axis(a).size))

    def _is_affected(d) -> bool:
        for a in other_axes:
            if mesh.position(d, a) not in selected[a]:
                return False
        return True

    affected_devs = [d for d in mesh.devices if _is_affected(d)]
    complement_devs = [d for d in mesh.devices if not _is_affected(d)]

    # Per-other-axis "scoped unit" size = product of len(selected[a]).
    scoped_unit = 1
    for a in other_axes:
        scoped_unit *= len(selected[a])
    if len(new_devices) % scoped_unit != 0:
        raise ValueError(
            f"grow_mesh_scoped: |D_new|={len(new_devices)} is not a multiple "
            f"of scoped unit size {scoped_unit}"
        )
    added = len(new_devices) // scoped_unit

    affected_sizes: dict[str, int] = {axis_name: axis.size + added}
    for a in other_axes:
        affected_sizes[a] = len(selected[a])
    complement_sizes: dict[str, int] = {axis_name: axis.size}
    for a in other_axes:
        complement_sizes[a] = mesh.axis(a).size - len(selected[a])

    subgroups: list[Subgroup] = []
    affected_kept = list(affected_devs) + list(new_devices)
    if affected_kept:
        subgroups.append(
            Subgroup(
                devices=affected_kept,
                axis_sizes=affected_sizes,
                anchor={a: selected[a][0] for a in other_axes if selected[a]},
            )
        )
    if complement_devs:
        subgroups.append(
            Subgroup(
                devices=complement_devs,
                axis_sizes=complement_sizes,
            )
        )

    flat = list(mesh.devices) + list(new_devices)
    new_axes = [
        Axis(
            name=a.name,
            size=max(sg.axis_sizes[a.name] for sg in subgroups),
            type=a.type,
        )
        for a in mesh.axes
    ]
    return TypedDeviceMesh(
        devices=flat,
        axes=new_axes,
        shape_mode="heterogeneous",
        subgroups=subgroups,
        hetero_axis=axis_name,
    )


__all__ = [
    "shrink_mesh_cohort",
    "grow_mesh_cohort",
    "shrink_mesh_scoped",
    "grow_mesh_scoped",
]
