"""CheckpointFallback — last resort: full save + world rebuild + load (grammar §4.7)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fluidft.compute.state import TrainingState


@dataclass
class CheckpointFallback:
    """The escape hatch: persist all state, rebuild the world, restore.

    This *is* a transition (per the corrected grammar §10), but it costs the
    full checkpoint roundtrip — orders of magnitude slower than the in-memory
    transitions. The planner picks it only when nothing else is feasible.
    """

    checkpoint_path: str = "/tmp/fluidft-fallback"

    def is_valid(self, state: "TrainingState") -> bool:
        return True

    def plan(self, state: "TrainingState") -> list[str]:
        return [
            "Quiesce(may_timeout=True)",
            f"SaveCheckpoint({self.checkpoint_path})",
            "RebuildWorld",
            f"LoadCheckpoint({self.checkpoint_path})",
        ]

    def apply(self, state: "TrainingState"):
        """Realize: drop FAILED devices from the mesh; everything else preserved.

        The plan includes a save / world-rebuild / load roundtrip via
        :func:`fluidft.backend.torch.ops.save_checkpoint` and :func:`fluidft.backend.torch.ops.load_checkpoint`,
        which use :mod:`torch.distributed.checkpoint` (DCP) when distributed
        is initialized and fall back to ``torch.save`` otherwise.

        The post-recovery logical state has the same tensors, optimizer state,
        layout (placements), and micro-batch size, but only live devices in
        the mesh. If all devices in some Replicated unit are FAILED, that
        unit's position is dropped from the corresponding axis.

        For the planner / cost model we conservatively assume the same shape
        (the world rebuild can handle any survivor count); we only filter
        DeviceState.FAILED out of the global device list.
        """
        from fluidft.compute.objects import DeviceState
        from fluidft.compute.state import TrainingState
        from fluidft.compute.transitions import TransitionResult

        live = [d for d in state.devices if d.state is not DeviceState.FAILED]
        new_state = TrainingState(
            devices=live,
            mesh=state.mesh,
            tensors=list(state.tensors),
            layout=state.layout.shallow_copy(),
            optimizer_state=dict(state.optimizer_state),
            micro_batch_size=state.micro_batch_size,
            layer_mem_bytes=state.layer_mem_bytes,
            computation_graph=state.computation_graph,
        )
        return TransitionResult(new_state=new_state, plan=self.plan(state))
