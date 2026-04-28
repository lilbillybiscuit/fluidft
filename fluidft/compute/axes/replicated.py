"""Replicated axis (grammar §2.2): used by DP, FSDP-replicated dimension.

Each structural unit holds a complete, independent copy of all parameters and
optimizer state. Losing a unit loses capacity but not data.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from fluidft.compute.axes.base import AxisType
from fluidft.compute.axes._mesh_helpers import shrink_mesh_cohort, grow_mesh_cohort
from fluidft.compute.objects import Replicate

if TYPE_CHECKING:
    from fluidft.compute.objects import (
        Device,
        Layout,
        Placement,
        Scope,
        TensorMeta,
        TypedDeviceMesh,
    )


class Replicated(AxisType):
    name = "Replicated"

    def default_placement(self, tensor: "TensorMeta") -> "Placement":
        return Replicate()

    def shrink_valid(
        self,
        k: int,
        k_prime: int,
        tensors: list["TensorMeta"],
        layout: "Layout",
        axis_name: str,
    ) -> bool:
        # Always valid as long as at least one unit survives. Min-size policy is
        # checked by the planner / policy layer, not here.
        return 1 <= k_prime < k

    def shrink_mesh(
        self,
        mesh: "TypedDeviceMesh",
        axis_name: str,
        k_prime: int,
        scope: Optional["Scope"] = None,
    ) -> "TypedDeviceMesh":
        """Replicated shrink: drop ``(k - k')`` whole units (highest-position first).

        Cohort: drop the top units uniformly across the axis; result remains
        rectangular. Local/Scoped on a Replicated axis is meaningless (every
        unit holds an identical copy) and degenerates to Cohort, so we accept
        any scope and behave the same way.
        """
        return shrink_mesh_cohort(mesh, axis_name, k_prime)

    def grow_valid(
        self,
        k: int,
        k_prime: int,
        new_devices: list["Device"],
        tensors: list["TensorMeta"],
        layout: "Layout",
        axis_name: str,
    ) -> bool:
        if k_prime <= k:
            return False
        # Need exactly (k_prime - k) * unit_size new devices.
        expected = (k_prime - k) * layout.mesh.unit_size(axis_name)
        return len(new_devices) == expected

    def grow_mesh(
        self,
        mesh: "TypedDeviceMesh",
        axis_name: str,
        new_devices: list["Device"],
        scope: Optional["Scope"] = None,
    ) -> "TypedDeviceMesh":
        """Replicated grow: append ``len(new_devices) / unit`` whole units.

        New replicas receive a complete state copy via ``BroadcastState`` at
        runtime (the static mesh structure is what we return here). Cohort
        only; non-Cohort scopes degenerate to Cohort because Replicated units
        are by definition identical.
        """
        return grow_mesh_cohort(mesh, axis_name, new_devices)

    def unit_size(self, mesh: "TypedDeviceMesh", axis_name: str) -> int:
        return mesh.unit_size(axis_name)
