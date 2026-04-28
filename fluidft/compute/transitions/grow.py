"""Grow(a, k', D_new) — expand axis a from k to k' using new devices (grammar §4.2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from fluidft.compute.objects import COHORT, Scope

if TYPE_CHECKING:
    from fluidft.compute.objects import Device
    from fluidft.compute.state import TrainingState


@dataclass
class Grow:
    axis_name: str
    new_size: int
    new_devices: list["Device"]
    # Default to Cohort to preserve the existing behavior of all callers
    # written against the pre-scope API.
    scope: Scope = field(default=COHORT)

    def is_valid(self, state: "TrainingState") -> bool:
        axis = state.mesh.axis(self.axis_name)
        return axis.type.grow_valid(
            k=axis.size,
            k_prime=self.new_size,
            new_devices=self.new_devices,
            tensors=state.tensors,
            layout=state.layout,
            axis_name=self.axis_name,
        )

    def plan(self, state: "TrainingState") -> list[str]:
        from fluidft.compute.axes import Replicated, Sharded, Staged

        scope_tag = "Cohort" if self.scope.is_cohort() else self.scope.kind.capitalize()
        axis = state.mesh.axis(self.axis_name)
        if isinstance(axis.type, Replicated):
            return [
                "Quiesce",
                f"BroadcastState(peer->{[d.id for d in self.new_devices]})",
                "InitSubgroups",
                f"RebuildGroups({self.axis_name},{self.new_size},{scope_tag})",
            ]
        if isinstance(axis.type, Sharded):
            ops = ["Quiesce"]
            for t in state.tensors:
                if t.role == "parameter":
                    ops.append(f"Redistribute({t.fqn},scope={scope_tag})")
                    ops.append(f"MigrateOpt({t.fqn})")
            ops.append(
                f"RebuildGroups({self.axis_name},{self.new_size},{scope_tag})"
            )
            if not self.scope.is_cohort():
                ops.append(
                    f"RebuildCrossMeshAggregation({scope_tag},complement)"
                )
            return ops
        if isinstance(axis.type, Staged):
            ops = ["Quiesce"]
            ops.append(f"RedistributeLayers(scope={scope_tag})")
            ops.append("MigrateOptLayers")
            ops.append(
                f"RebuildGroups({self.axis_name},{self.new_size},{scope_tag})"
            )
            ops.append(f"RebuildSchedule({scope_tag})")
            if not self.scope.is_cohort():
                ops.append(
                    f"RebuildCrossMeshAggregation({scope_tag},complement)"
                )
            return ops
        raise NotImplementedError(f"Grow not implemented for axis type {axis.type!r}")

    def apply(self, state: "TrainingState"):
        """Realize a Grow on a Replicated, Sharded, or Staged axis.

        Replicated: append one or more units; placements are unchanged
        (every replica is identical); new ranks default to ``omega = 1.0``.
        The runtime plan emits BroadcastState to copy parameters and
        optimizer state to the new replicas.

        Sharded: append units; per-rank shard size shrinks (shape[dim] /
        new_size). The runtime plan emits Redistribute + MigrateOpt over a
        bridge PG (see `fluidft.backend.torch.ops.bridge_pg` and the patched
        `_fluidft_grow_redistribute` in PyTorch's _redistribute.py).

        Staged: append units; layers are re-partitioned (Staged.grow_effect
        recomputes the contiguous assignment). Layer modules are migrated
        via `fluidft.backend.torch.pipeline.PipelineRuntime.migrate_to`.
        """
        from fluidft.compute.axes import Replicated, Sharded, Staged
        from fluidft.compute.objects import Layout
        from fluidft.compute.state import TrainingState
        from fluidft.compute.transitions import TransitionResult

        axis = state.mesh.axis(self.axis_name)
        added = self.new_size - axis.size
        if added <= 0:
            raise ValueError(
                f"Grow.new_size ({self.new_size}) must be greater than the "
                f"current axis size ({axis.size})"
            )
        if not isinstance(axis.type, (Replicated, Sharded, Staged)):
            raise NotImplementedError(
                f"Grow.apply for axis type {axis.type!r} is not implemented"
            )

        unit = state.mesh.unit_size(self.axis_name)
        expected_devs = added * unit
        if len(self.new_devices) != expected_devs:
            raise ValueError(
                f"Grow on axis {self.axis_name!r} from {axis.size} to "
                f"{self.new_size} needs {expected_devs} new devices "
                f"({added} units * {unit} per unit), got {len(self.new_devices)}"
            )

        # Compute the new mesh via the axis's grow_mesh (Cohort or Scoped).
        new_mesh = axis.type.grow_mesh(
            state.mesh, self.axis_name, self.new_devices, self.scope
        )

        # Compute the new layout via the axis's grow_effect (layout-level
        # bookkeeping; meaningful for Staged, identity for Replicated/Sharded).
        post_effect = axis.type.grow_effect(
            state.layout, self.axis_name, self.new_devices,
        )

        # Re-anchor the layout on the new mesh and merge omegas.
        omega = dict(state.layout.omega)
        omega.update({d.id: 1.0 for d in self.new_devices})
        new_layout = Layout(
            mesh=new_mesh,
            pi=dict(post_effect.pi),
            omega=omega,
            stage_assignment={
                k: list(v) for k, v in post_effect.stage_assignment.items()
            },
        )

        new_devices = list(state.devices)
        existing_ids = {d.id for d in new_devices}
        for d in self.new_devices:
            if d.id not in existing_ids:
                new_devices.append(d)

        new_state = TrainingState(
            devices=new_devices,
            mesh=new_mesh,
            tensors=list(state.tensors),
            layout=new_layout,
            optimizer_state=dict(state.optimizer_state),
            micro_batch_size=state.micro_batch_size,
            layer_mem_bytes=state.layer_mem_bytes,
            computation_graph=state.computation_graph,
        )
        return TransitionResult(new_state=new_state, plan=self.plan(state))
