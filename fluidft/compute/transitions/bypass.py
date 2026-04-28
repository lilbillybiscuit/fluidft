"""Bypass(d) — single-shot zeroing of d's gradient contribution (grammar §4.6, single-shot only)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fluidft.compute.objects import Device
    from fluidft.compute.state import TrainingState


@dataclass
class Bypass:
    """Single-shot bypass of `device` for the next aggregation.

    Per the grammar (§4.6 as edited): persistent bypass violates the AdamW
    deviation bound; only single-shot is supported. The transition installs a
    one-shot omega override and restores it after the next allreduce.
    """

    device: "Device"

    def is_valid(self, state: "TrainingState") -> bool:
        from fluidft.compute.axes import Replicated

        # At least one axis containing this device must be Replicated; otherwise
        # we cannot meaningfully zero a contribution (sharded participation is
        # essential for correctness).
        for axis in state.mesh.axes:
            try:
                state.mesh.position(self.device, axis.name)
            except (KeyError, ValueError):
                continue
            if isinstance(axis.type, Replicated):
                return True
        return False

    def plan(self, state: "TrainingState") -> list[str]:
        return [f"UpdateHook(omega[{self.device.id}]=0, one_shot=True)"]

    def apply(self, state: "TrainingState"):
        """Single-shot Bypass: structural state is unchanged.

        Per the grammar (§4.6 as edited), Bypass is one-shot only: the omega
        override applies for *one* aggregation step and is then restored. The
        static post-transition state therefore equals the input state. The
        runtime is responsible for installing and tearing down the hook around
        the single step, which is what the plan op `UpdateHook(..., one_shot=True)`
        encodes.
        """
        from fluidft.compute.transitions import TransitionResult

        return TransitionResult(new_state=state, plan=self.plan(state))
