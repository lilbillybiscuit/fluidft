"""Shared low-level realization helpers for transitions.

Reused by `DropUnit.apply`, `Shrink.apply` (Replicated and Sharded), etc.
Each helper returns a fresh `TrainingState` whose `layout.mesh` invariant
holds (`layout.mesh is mesh`), and which preserves all optimizer state /
tensor metadata that did not need to change.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fluidft.compute.state import TrainingState


def drop_axis_position(
    state: "TrainingState", axis_name: str, position: int
) -> "TrainingState":
    """Return a new TrainingState with the unit at (axis_name, position) removed.

    Works for any axis type. The mesh shrinks by one along the named axis;
    devices at the dropped position are filtered out of `state.devices`;
    `omega` entries for those devices are dropped. Tensor metadata,
    optimizer-state metadata, and the per-tensor placement map (pi) are
    preserved as-is. C5 still holds because placements were unchanged.

    The *physical* implication for a Sharded axis is that the surviving
    positions must absorb the dropped shard's data; that is encoded by the
    transition's plan ops (`Redistribute`, `MigrateOpt`) and applied at
    runtime by `fluidft.backend.torch.ops.redistribute`. The static post-state described
    here is what the planner reasons about.
    """
    from fluidft.compute.objects import Layout
    from fluidft.compute.state import TrainingState

    new_mesh = state.mesh.without_position(axis_name, position)
    survived_ids = {d.id for d in new_mesh.devices}
    layout_kwargs = {
        "mesh": new_mesh,
        "pi": dict(state.layout.pi),
        "omega": {did: w for did, w in state.layout.omega.items() if did in survived_ids},
    }
    # Preserve stage assignment if Layout supports it.
    sa = getattr(state.layout, "stage_assignment", None)
    if sa is not None:
        layout_kwargs["stage_assignment"] = {k: list(v) for k, v in sa.items()}
    new_layout = Layout(**layout_kwargs)
    new_devices = [d for d in state.devices if d.id in survived_ids]
    return TrainingState(
        devices=new_devices,
        mesh=new_mesh,
        tensors=list(state.tensors),
        layout=new_layout,
        optimizer_state=dict(state.optimizer_state),
        micro_batch_size=state.micro_batch_size,
        layer_mem_bytes=state.layer_mem_bytes,
        computation_graph=getattr(state, "computation_graph", None),
    )


__all__ = ["drop_axis_position"]
