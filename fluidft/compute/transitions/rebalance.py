"""Rebalance — adjust work weights omega for non-uniform aggregation (grammar §4.4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fluidft.compute.state import TrainingState


@dataclass
class Rebalance:
    """Set new omega weights on the affected devices.

    Per grammar §4.4: omega' = alpha for each affected device (proportional to
    measured throughput); UpdateHook re-installs the DDP comm hook with the new
    weights. No group rebuild.
    """

    new_omega: dict[int, float] = field(default_factory=dict)

    def is_valid(self, state: "TrainingState") -> bool:
        # Validity: omega values must be non-negative and not all zero.
        if not self.new_omega:
            return False
        if any(w < 0 for w in self.new_omega.values()):
            return False
        if all(w == 0 for w in self.new_omega.values()):
            return False
        return True

    def plan(self, state: "TrainingState") -> list[str]:
        return ["UpdateHook(weighted_allreduce)"]

    def apply(self, state: "TrainingState"):
        """Realize: update layout.omega in place; mesh and placements unchanged."""
        from fluidft.compute.objects import Layout
        from fluidft.compute.state import TrainingState
        from fluidft.compute.transitions import TransitionResult

        new_omega = dict(state.layout.omega)
        for did, w in self.new_omega.items():
            new_omega[did] = float(w)
        new_layout = Layout(mesh=state.mesh, pi=dict(state.layout.pi), omega=new_omega)
        new_state = TrainingState(
            devices=list(state.devices),
            mesh=state.mesh,
            tensors=list(state.tensors),
            layout=new_layout,
            optimizer_state=dict(state.optimizer_state),
            micro_batch_size=state.micro_batch_size,
            layer_mem_bytes=state.layer_mem_bytes,
        )
        return TransitionResult(new_state=new_state, plan=self.plan(state))
