"""Sharded axis (grammar §2.2): used by TP, CP, FSDP-sharded dimension.

Tensors are split across devices along this axis. Losing a device loses an
irreplaceable shard. The critical constraint is divisibility: the new axis size
must divide every sharded tensor's sharded dimension.
"""

from __future__ import annotations

from math import gcd
from typing import TYPE_CHECKING, Optional

from fluidft.compute.axes._mesh_helpers import (
    grow_mesh_cohort,
    grow_mesh_scoped,
    shrink_mesh_cohort,
    shrink_mesh_scoped,
)
from fluidft.compute.axes.base import AxisType
from fluidft.compute.objects import Shard

if TYPE_CHECKING:
    from fluidft.compute.objects import (
        Device,
        Layout,
        Placement,
        Scope,
        TensorMeta,
        TypedDeviceMesh,
    )


class Sharded(AxisType):
    name = "Sharded"

    # The default placement for Sharded is "shard along dim 0", which matches
    # PyTorch's most common convention. Users typically override per-tensor.
    default_shard_dim: int = 0

    def __init__(self, default_shard_dim: int = 0) -> None:
        self.default_shard_dim = default_shard_dim

    def default_placement(self, tensor: "TensorMeta") -> "Placement":
        return Shard(self.default_shard_dim)

    # -------------------------------------------------------------------------

    def shrink_valid(
        self,
        k: int,
        k_prime: int,
        tensors: list["TensorMeta"],
        layout: "Layout",
        axis_name: str,
    ) -> bool:
        """Grammar Definition 4.2 (Shard Divisibility).

        For every tensor with placement Shard(dim) on this axis, k_prime must
        divide shape[dim]. Tensors not sharded along this axis impose no
        constraint.
        """
        if not (1 <= k_prime < k):
            return False
        for t in tensors:
            placement = layout.placement(t.fqn, axis_name)
            if isinstance(placement, Shard):
                if t.shape[placement.dim] % k_prime != 0:
                    return False
        return True

    def shrink_mesh(
        self,
        mesh: "TypedDeviceMesh",
        axis_name: str,
        k_prime: int,
        scope: Optional["Scope"] = None,
    ) -> "TypedDeviceMesh":
        """Sharded shrink: dispatches to Cohort or Scoped helper.

        Tensors with ``Shard(dim)`` keep their placement; the per-device shard
        size shrinks to ``shape[dim] / k_prime`` for the affected groups.
        Cross-mesh redistribute is the runtime operation that actually moves
        the data; the static post-state is what we return here.
        """
        from fluidft.compute.objects import COHORT

        s = scope if scope is not None else COHORT
        if s.is_cohort():
            return shrink_mesh_cohort(mesh, axis_name, k_prime)
        return shrink_mesh_scoped(mesh, axis_name, k_prime, s)

    # -------------------------------------------------------------------------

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
        expected = (k_prime - k) * layout.mesh.unit_size(axis_name)
        if len(new_devices) != expected:
            return False
        # Same divisibility constraint as shrink: for every sharded tensor, the
        # new size must divide its sharded dim.
        for t in tensors:
            placement = layout.placement(t.fqn, axis_name)
            if isinstance(placement, Shard):
                if t.shape[placement.dim] % k_prime != 0:
                    return False
        return True

    def grow_mesh(
        self,
        mesh: "TypedDeviceMesh",
        axis_name: str,
        new_devices: list["Device"],
        scope: Optional["Scope"] = None,
    ) -> "TypedDeviceMesh":
        """Sharded grow: dispatches to Cohort or Scoped helper.

        Tensors keep their ``Shard`` placements; per-device shards shrink as
        the axis size grows. Materializing the new shards on ``new_devices``
        is the runtime concern (``Redistribute`` + ``MigrateOpt``).
        """
        from fluidft.compute.objects import COHORT

        s = scope if scope is not None else COHORT
        if s.is_cohort():
            return grow_mesh_cohort(mesh, axis_name, new_devices)
        return grow_mesh_scoped(mesh, axis_name, new_devices, s)

    def unit_size(self, mesh: "TypedDeviceMesh", axis_name: str) -> int:
        return mesh.unit_size(axis_name)

    # -------------------------------------------------------------------------
    # Helpers used by the planner / Policy
    # -------------------------------------------------------------------------

    @staticmethod
    def valid_sizes_for_transformer(H: int, H_f: int, n_h: int) -> list[int]:
        """ValidSizes = {k : k divides gcd(H, H_f, n_h)}.

        Per grammar §5.1.
        """
        g = gcd(gcd(H, H_f), n_h)
        return sorted(d for d in range(1, g + 1) if g % d == 0)
