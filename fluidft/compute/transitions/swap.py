"""Swap(d, d_s) — replace failed device d with spare d_s (grammar §4.5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fluidft.compute.objects import Device
    from fluidft.compute.state import TrainingState


@dataclass
class Swap:
    failed: "Device"
    spare: "Device"

    def is_valid(self, state: "TrainingState") -> bool:
        from fluidft.compute.objects import DeviceState

        if self.spare.state is not DeviceState.SPARE:
            return False
        # Memory check: spare can hold what failed was holding.
        if self.spare.mem < self.failed.mem:
            return False
        # Reachable() check is currently a structural placeholder; in practice
        # this comes from a feasibility probe (see grammar §4.5 / §5.3 note).
        return True

    def plan(self, state: "TrainingState") -> list[str]:
        return [
            "Quiesce",
            f"BroadcastState(peer->{self.spare.id})",
            "RebuildGroups(swap)",
        ]

    def apply(self, state: "TrainingState"):
        """Realize: substitute `failed` with `spare` in the mesh; placements unchanged.

        The spare's state is upgraded to ACTIVE (it was SPARE) in the new mesh
        because it now participates in training. The failed device leaves the
        mesh entirely (and remains FAILED in the global device list, if the
        caller cares to track it).
        """
        from fluidft.compute.objects import DeviceState, Layout
        from fluidft.compute.state import TrainingState
        from fluidft.compute.transitions import TransitionResult

        from dataclasses import replace as _dc_replace

        active_spare = _dc_replace(self.spare, state=DeviceState.ACTIVE)
        new_mesh = state.mesh.with_swapped_device(self.failed.id, active_spare)

        omega = dict(state.layout.omega)
        omega.pop(self.failed.id, None)
        omega[active_spare.id] = 1.0
        new_layout = Layout(mesh=new_mesh, pi=dict(state.layout.pi), omega=omega)

        new_devices = []
        for d in state.devices:
            if d.id == self.failed.id:
                new_devices.append(_dc_replace(d, state=DeviceState.FAILED))
            elif d.id == self.spare.id:
                new_devices.append(active_spare)
            else:
                new_devices.append(d)
        if active_spare.id not in {d.id for d in new_devices}:
            new_devices.append(active_spare)

        new_state = TrainingState(
            devices=new_devices,
            mesh=new_mesh,
            tensors=list(state.tensors),
            layout=new_layout,
            optimizer_state=dict(state.optimizer_state),
            micro_batch_size=state.micro_batch_size,
            layer_mem_bytes=state.layer_mem_bytes,
        )
        return TransitionResult(new_state=new_state, plan=self.plan(state))
