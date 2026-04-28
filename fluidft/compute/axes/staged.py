"""Staged axis (grammar §2.2): used by Pipeline Parallelism.

Layers (not tensors) are partitioned across devices along this axis. A device
holds a subset of the model's layers. Losing a stage requires moving its layers
to surviving stages — provided their memory can absorb the additional layers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from fluidft.compute.axes._mesh_helpers import (
    grow_mesh_cohort,
    grow_mesh_scoped,
    shrink_mesh_cohort,
    shrink_mesh_scoped,
)
from fluidft.compute.axes.base import AxisType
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


class Staged(AxisType):
    """Staged axis. Layer assignment lives in `layout.pi`'s sibling structure
    or a dedicated `stage_assignment` dict on the layout extension.

    Per Definition 2.5: stage_assignment: layer_id -> stage_id, with stage_id
    in [0, axis_size).

    Note: the grammar models layer assignment as part of pi (with stage as the
    ``placement'' along the Staged axis), but it is conceptually distinct —
    layers are not tensors and don't have shard/replicate placements. We expose
    `layer_assignment(layout, axis_name)` as the canonical way to read it.
    """

    name = "Staged"

    def __init__(self, num_layers: Optional[int] = None) -> None:
        # num_layers is optional metadata; the actual assignment lives in the
        # layout under a special key (we use ``__pp_layer_<layer_id>`` as the
        # tensor_fqn key with a Stage placement; alternatively, layouts can
        # carry a `stage_assignment` dict). For simplicity, we use the layout
        # extension dict.
        self.num_layers = num_layers

    def default_placement(self, tensor: "TensorMeta") -> "Placement":
        # Tensors that live on a stage are *replicated* with respect to the
        # Staged axis; the stage selects which subset of devices holds them at
        # all. This is what makes C5 require Replicate along Staged axes.
        return Replicate()

    # -------------------------------------------------------------------------

    def shrink_valid(
        self,
        k: int,
        k_prime: int,
        tensors: list["TensorMeta"],
        layout: "Layout",
        axis_name: str,
    ) -> bool:
        """Grammar Definition 2.5 (Memory Absorption).

        Surviving stages must collectively be able to absorb the displaced
        layers. We approximate this with a simple per-stage memory budget:
        new_layers_per_stage = ceil(num_layers / k_prime), and each surviving
        device must have headroom = layer_mem * (new_layers - old_layers).
        """
        if not (1 <= k_prime < k):
            return False
        # Detailed memory check is deferred to C2 in state.py (which knows the
        # device.mem and layer memory cost). At the axis-type level, we only
        # check structural validity: k_prime >= 1 and < k.
        return True

    def shrink_mesh(
        self,
        mesh: "TypedDeviceMesh",
        axis_name: str,
        k_prime: int,
        scope: Optional["Scope"] = None,
    ) -> "TypedDeviceMesh":
        """Staged shrink: drop ``(k - k_prime)`` stages; layer reassignment
        happens in :meth:`shrink_effect` (layout level)."""
        from fluidft.compute.objects import COHORT

        s = scope if scope is not None else COHORT
        if s.is_cohort():
            return shrink_mesh_cohort(mesh, axis_name, k_prime)
        return shrink_mesh_scoped(mesh, axis_name, k_prime, s)

    def shrink_effect(
        self,
        layout: "Layout",
        axis_name: str,
        k_prime: int,
    ) -> "Layout":
        """Recompute layer-to-stage assignment for the smaller pipeline.

        Default policy: contiguous chunks (Staged.contiguous_assignment). If
        the layout has no prior assignment for this axis we infer num_layers
        from `self.num_layers`; otherwise we keep the existing num_layers
        and re-partition.
        """
        new = layout.shallow_copy()
        prior = layout.layer_assignment(axis_name)
        if prior:
            num_layers = len(prior)
        elif self.num_layers is not None:
            num_layers = self.num_layers
        else:
            return new  # no info -> nothing to recompute
        new.set_layer_assignment(
            axis_name, self.contiguous_assignment(num_layers, k_prime)
        )
        return new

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
        return len(new_devices) == expected

    def grow_mesh(
        self,
        mesh: "TypedDeviceMesh",
        axis_name: str,
        new_devices: list["Device"],
        scope: Optional["Scope"] = None,
    ) -> "TypedDeviceMesh":
        """Staged grow: append stages to the mesh; layer reassignment happens
        in :meth:`grow_effect` (layout level)."""
        from fluidft.compute.objects import COHORT

        s = scope if scope is not None else COHORT
        if s.is_cohort():
            return grow_mesh_cohort(mesh, axis_name, new_devices)
        return grow_mesh_scoped(mesh, axis_name, new_devices, s)

    def grow_effect(
        self,
        layout: "Layout",
        axis_name: str,
        new_devices: list["Device"],
    ) -> "Layout":
        """Recompute layer-to-stage assignment for the larger pipeline.

        Symmetric with `shrink_effect`: stages = old_size + (added units).
        Default policy is contiguous reassignment; the actual P2P movement
        of layer modules to the new stages is the caller's responsibility
        (see fluidft.backend.torch.pipeline.PipelineRuntime.migrate_to).
        """
        new = layout.shallow_copy()
        prior = layout.layer_assignment(axis_name)
        if prior:
            num_layers = len(prior)
        elif self.num_layers is not None:
            num_layers = self.num_layers
        else:
            return new
        old_size = layout.mesh.axis(axis_name).size
        unit = layout.mesh.unit_size(axis_name)
        added_units = len(new_devices) // unit if unit > 0 else len(new_devices)
        new_size = old_size + added_units
        new.set_layer_assignment(
            axis_name, self.contiguous_assignment(num_layers, new_size)
        )
        return new

    def unit_size(self, mesh: "TypedDeviceMesh", axis_name: str) -> int:
        return mesh.unit_size(axis_name)

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def contiguous_assignment(num_layers: int, num_stages: int) -> list[int]:
        """Default: contiguous chunks. layer i -> stage i // chunk_size.

        Returns a list of length num_layers where entry i is the stage id of
        layer i.
        """
        if num_stages <= 0 or num_layers <= 0:
            raise ValueError("num_layers and num_stages must be positive")
        # Use a slightly more even partition than naive ``i // (n/k)``: spread
        # the remainder across the first stages.
        base = num_layers // num_stages
        extra = num_layers % num_stages
        assignment: list[int] = []
        layer = 0
        for stage in range(num_stages):
            count = base + (1 if stage < extra else 0)
            assignment.extend([stage] * count)
            layer += count
        return assignment
