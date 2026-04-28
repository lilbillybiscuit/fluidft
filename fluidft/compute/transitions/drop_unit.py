"""DropUnit(a, p) — drop the structural unit at position p along Replicated axis a (grammar §4.3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fluidft.compute.state import TrainingState
    from fluidft.compute.transitions import TransitionResult


@dataclass
class DropUnit:
    """Drop the unit at axis_position along axis_name. Equivalent to Shrink for
    Replicated axes, but explicit about which unit is removed (so we know what
    to skip from the topology). C5 ensures no data is lost."""

    axis_name: str
    axis_position: int

    def is_valid(self, state: "TrainingState") -> bool:
        from fluidft.compute.axes import Replicated

        axis = state.mesh.axis(self.axis_name)
        if not isinstance(axis.type, Replicated):
            return False
        if axis.size < 2:
            return False
        if not (0 <= self.axis_position < axis.size):
            return False
        return True

    def plan(self, state: "TrainingState") -> list[str]:
        # The fast path: ncclCommSplit-routed RebuildGroups.
        new_size = state.mesh.axis(self.axis_name).size - 1
        return [
            "Quiesce",
            f"RebuildGroups({self.axis_name},{new_size},split)",
        ]

    def apply(self, state: "TrainingState") -> "TransitionResult":
        """Realize: shrink the mesh by removing the failing unit's devices.

        Layout placements are unchanged (Replicated axis: every position holds
        the same data). Optimizer state metadata is unchanged. Tensors are
        unchanged. Devices in the dropped unit are excluded from the new mesh
        and from `state.devices`.
        """
        from fluidft.compute.transitions import TransitionResult
        from fluidft.compute.transitions._helpers import drop_axis_position

        new_state = drop_axis_position(state, self.axis_name, self.axis_position)
        return TransitionResult(new_state=new_state, plan=self.plan(state))
