"""Shrink(a, k', sigma) — reduce axis a's size from k to k' within scope sigma (grammar §4.1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from fluidft.compute.objects import COHORT, Scope

if TYPE_CHECKING:
    from fluidft.compute.state import TrainingState


@dataclass
class Shrink:
    """Reduce ``axis_name`` from its current size to ``new_size`` within ``scope``.

    Plan depends on axis type and scope:

    - Replicated: ``Quiesce`` -> ``RebuildGroups(a, k', sigma)``
    - Sharded:    ``Quiesce`` -> for each tensor: ``Redistribute`` +
      ``MigrateOpt`` -> ``RebuildGroups(a, k', sigma)`` -> (if non-Cohort)
      ``RebuildCrossMeshAggregation(sigma, complement(sigma))``
    - Staged:     ``Quiesce`` -> for each migrated layer: ``Redistribute`` +
      ``MigrateOpt`` -> ``RebuildGroups`` -> ``RebuildSchedule(sigma)``
      -> (if non-Cohort) ``RebuildCrossMeshAggregation(sigma, complement(sigma))``
    """

    axis_name: str
    new_size: int
    # Default to Cohort to preserve the existing behavior of all callers
    # written against the pre-scope API.
    scope: Scope = field(default=COHORT)

    def is_valid(self, state: "TrainingState") -> bool:
        axis = state.mesh.axis(self.axis_name)
        return axis.type.shrink_valid(
            k=axis.size,
            k_prime=self.new_size,
            tensors=state.tensors,
            layout=state.layout,
            axis_name=self.axis_name,
        )

    def plan(self, state: "TrainingState") -> list[str]:
        from fluidft.compute.axes import Replicated, Sharded, Staged  # local

        scope_tag = "Cohort" if self.scope.is_cohort() else self.scope.kind.capitalize()
        axis = state.mesh.axis(self.axis_name)
        if isinstance(axis.type, Replicated):
            return [
                "Quiesce",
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
        raise NotImplementedError(f"Shrink not implemented for axis type {axis.type!r}")

    def apply(self, state: "TrainingState"):
        """Realize a Shrink for any axis type, in either Cohort or Scoped/Local mode.

        Cohort path (rectangular -> rectangular):
          Replicated: sequentially drop the highest-index unit until size == new_size.
          Sharded:    same structural drop; the *plan* records ``Redistribute`` +
                      ``MigrateOpt`` per parameter.
          Staged:     same structural drop, plus a layer-reassignment pass via
                      ``Staged.shrink_effect``.

        Scoped/Local path (rectangular -> heterogeneous):
          The new mesh is built by ``axis.type.shrink_mesh(scope=...)`` which
          partitions devices into an affected subgroup (with ``axis_name`` shrunk
          to ``new_size``) and a complement subgroup (unchanged). The layout's
          placements are preserved; cross-mesh gradient aggregation is set up by
          the runtime via ``RebuildCrossMeshAggregation``.
        """
        from fluidft.compute.axes import Replicated, Sharded, Staged
        from fluidft.compute.objects import Layout
        from fluidft.compute.state import TrainingState
        from fluidft.compute.transitions import TransitionResult
        from fluidft.compute.transitions._helpers import drop_axis_position
        from fluidft.compute.transitions.drop_unit import DropUnit

        axis = state.mesh.axis(self.axis_name)

        # ---------------------------------------------------------------- Cohort
        if self.scope.is_cohort():
            if isinstance(axis.type, Replicated):
                cur = state
                n_drop = axis.size - self.new_size
                full_plan: list[str] = []
                for _ in range(n_drop):
                    pos = cur.mesh.axis(self.axis_name).size - 1
                    step = DropUnit(axis_name=self.axis_name, axis_position=pos).apply(cur)
                    full_plan.extend(step.plan)
                    cur = step.new_state
                return TransitionResult(new_state=cur, plan=full_plan or self.plan(state))

            if isinstance(axis.type, Sharded):
                if not axis.type.shrink_valid(
                    k=axis.size, k_prime=self.new_size,
                    tensors=state.tensors, layout=state.layout, axis_name=self.axis_name,
                ):
                    raise ValueError(
                        f"Shrink({self.axis_name}, {self.new_size}) violates Shard "
                        f"divisibility on Sharded axis"
                    )
                cur = state
                n_drop = axis.size - self.new_size
                for _ in range(n_drop):
                    pos = cur.mesh.axis(self.axis_name).size - 1
                    cur = drop_axis_position(cur, self.axis_name, pos)
                return TransitionResult(new_state=cur, plan=self.plan(state))

            if isinstance(axis.type, Staged):
                cur = state
                n_drop = axis.size - self.new_size
                for _ in range(n_drop):
                    pos = cur.mesh.axis(self.axis_name).size - 1
                    cur = drop_axis_position(cur, self.axis_name, pos)
                new_layout = axis.type.shrink_effect(
                    cur.layout, self.axis_name, self.new_size
                )
                cur = TrainingState(
                    devices=cur.devices,
                    mesh=cur.mesh,
                    tensors=cur.tensors,
                    layout=new_layout,
                    optimizer_state=dict(cur.optimizer_state),
                    micro_batch_size=cur.micro_batch_size,
                    layer_mem_bytes=cur.layer_mem_bytes,
                    computation_graph=cur.computation_graph,
                )
                return TransitionResult(new_state=cur, plan=self.plan(state))

            raise NotImplementedError(
                f"Shrink.apply (Cohort) for axis type {axis.type!r} is not yet implemented"
            )

        # ----------------------------------------------------------- Scoped / Local
        # Build the heterogeneous post-mesh via the axis's shrink_mesh.
        new_mesh = axis.type.shrink_mesh(state.mesh, self.axis_name, self.new_size, self.scope)
        # Preserve placements (they are per-(tensor,axis); the heterogeneous mesh
        # carries the same axes). Drop omegas for devices that left the mesh.
        survivor_ids = {d.id for d in new_mesh.devices}
        new_layout = Layout(
            mesh=new_mesh,
            pi=dict(state.layout.pi),
            omega={did: w for did, w in state.layout.omega.items() if did in survivor_ids},
            stage_assignment={k: list(v) for k, v in state.layout.stage_assignment.items()},
        )
        new_devices = [d for d in state.devices if d.id in survivor_ids]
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
