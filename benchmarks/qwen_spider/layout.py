"""Build a real multi-axis FluidFT LayoutState mirroring an
(dp, pp, tp) torch.distributed mesh, with TP/DP realizations registered
and ownership wired so the planner produces non-trivial decisions.
"""

from __future__ import annotations

import fluidft as flft
from fluidft.core.state import (
    AxisSpec,
    Device,
    LayoutState,
    MeshSpec,
    Organization,
    OwnershipTable,
    RealizationSpec,
    RecoverySource,
    RegionKind,
    SourceTable,
    StateRegion,
    StorageRef,
)


def build_layout(world: int, dp: int, pp: int, tp: int, *, model_bytes: int, policy) -> LayoutState:
    if dp * pp * tp != world:
        raise ValueError(f"dp*pp*tp ({dp*pp*tp}) != world ({world})")

    per_rank = max(model_bytes // world, 1)
    devices = {
        str(r): Device(
            id=str(r),
            node_id=f"node{r // 8}",
            type="cuda",
            global_rank=r,
            local_rank=r % 8,
            memory_bytes=140 * 1024**3,  # H200 ~140 GB usable
        )
        for r in range(world)
    }
    axes = []
    if dp > 1:
        axes.append(AxisSpec("dp", dp, min_size=1))
    if pp > 1:
        axes.append(AxisSpec("pp", pp, min_size=1))
    if tp > 1:
        axes.append(AxisSpec("tp", tp, min_size=1))
    if not axes:
        axes.append(AxisSpec("dp", 1, min_size=1))

    mesh = MeshSpec(
        name="train",
        axes=tuple(axes),
        device_ids=tuple(str(r) for r in range(world)),
    )

    realizations = []
    if dp > 1:
        realizations.append(RealizationSpec("dp_replicas", "data_parallel", ("dp",)))
    if tp > 1:
        realizations.append(RealizationSpec("tp_shard", "tensor_parallel", ("tp",)))
    if pp > 1:
        realizations.append(RealizationSpec("pp_stage", "pipeline_parallel", ("pp",)))

    regions = {
        "params": StateRegion("params", RegionKind.PARAM, "exact"),
        "optimizer": StateRegion("optimizer", RegionKind.OPTIMIZER, "exact"),
        "rng": StateRegion("rng", RegionKind.RNG, "replayable"),
        "sampler": StateRegion("sampler", RegionKind.SAMPLER, "replayable"),
    }
    sources = SourceTable(
        {
            region_id: [
                RecoverySource(
                    kind="live_owner",
                    ref=StorageRef(kind="device", location="all", device_id=None),
                )
            ]
            for region_id in regions
        }
    )

    return LayoutState(
        devices=devices,
        organization=Organization(meshes={"train": mesh}),
        realizations=tuple(realizations),
        regions=regions,
        sources=sources,
        policy=policy,
    )
