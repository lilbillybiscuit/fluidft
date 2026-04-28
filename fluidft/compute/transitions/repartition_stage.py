"""RepartitionStage -- exact-position recovery for a failed pipeline stage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from fluidft.compute.state import TrainingState
    from fluidft.compute.transitions import TransitionResult


StageStateSource = Literal[
    "dp_peer",
    "checkpoint",
    "replicated_stage_cache",
    "spare",
]


@dataclass
class RepartitionStage:
    """Recover a Staged axis by dropping one failed stage and repartitioning layers.

    This differs from ``Shrink(axis, k-1)`` in one important way: ``Shrink`` is
    a cohort-size operator and drops the highest position by convention, while
    PP recovery must remove the *failed* stage position.  This transition is
    therefore the correct logical primitive for a PP-only rank failure or for a
    full structural PP-unit loss.
    """

    axis_name: str
    failed_position: int
    state_source: StageStateSource = "dp_peer"

    def is_valid(self, state: "TrainingState") -> bool:
        from fluidft.compute.axes import Staged

        axis = state.mesh.axis(self.axis_name)
        if not isinstance(axis.type, Staged):
            return False
        if axis.size < 2:
            return False
        if not (0 <= self.failed_position < axis.size):
            return False
        return axis.type.shrink_valid(
            k=axis.size,
            k_prime=axis.size - 1,
            tensors=state.tensors,
            layout=state.layout,
            axis_name=self.axis_name,
        )

    def plan(self, state: "TrainingState") -> list[str]:
        axis = state.mesh.axis(self.axis_name)
        new_size = axis.size - 1
        return [
            "AbortPipelineWindow",
            "RollbackToBoundary(optimizer_step)",
            f"RestoreStageState(source={self.state_source})",
            f"RedistributeLayers(drop={self.failed_position})",
            "MigrateOptLayers",
            f"RebuildGroups({self.axis_name},{new_size},exact)",
            "RebuildSchedule(exact)",
            "ReplayStep",
        ]

    def apply(self, state: "TrainingState") -> "TransitionResult":
        from dataclasses import replace

        from fluidft.compute.axes import Staged
        from fluidft.compute.objects import DeviceState, Layout
        from fluidft.compute.state import TrainingState
        from fluidft.compute.transitions import TransitionResult

        axis = state.mesh.axis(self.axis_name)
        if not isinstance(axis.type, Staged):
            raise ValueError(
                f"RepartitionStage requires a Staged axis, got {axis.type!r}"
            )
        if not self.is_valid(state):
            raise ValueError(
                f"RepartitionStage({self.axis_name}, {self.failed_position}) "
                "is not valid for this state"
            )

        dropped_ids = {
            d.id for d in state.mesh.unit(self.axis_name, self.failed_position)
        }
        new_mesh = state.mesh.without_position(self.axis_name, self.failed_position)
        survivor_ids = {d.id for d in new_mesh.devices}

        pre_layout = Layout(
            mesh=new_mesh,
            pi=dict(state.layout.pi),
            omega={
                did: weight
                for did, weight in state.layout.omega.items()
                if did in survivor_ids
            },
            stage_assignment={
                k: list(v) for k, v in state.layout.stage_assignment.items()
            },
        )
        new_layout = axis.type.shrink_effect(
            pre_layout,
            self.axis_name,
            new_mesh.axis(self.axis_name).size,
        )

        new_devices = []
        for d in state.devices:
            if d.id in dropped_ids:
                new_devices.append(replace(d, state=DeviceState.FAILED))
            else:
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


__all__ = ["RepartitionStage", "StageStateSource"]
