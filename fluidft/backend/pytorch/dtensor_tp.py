"""DTensor tensor-parallel shard-map and live-reshard helpers."""

from __future__ import annotations

import contextlib
import contextvars
import os
import time
from dataclasses import replace
from typing import Any

from fluidft.core.state import (
    LayoutState,
    MeshSpec,
    RegionKind,
    ShardIdentity,
    ShardMap,
    ShardTransferPlan,
    StateRegion,
)


_BRIDGE_PG_VAR: contextvars.ContextVar = contextvars.ContextVar(
    "fluidft_bridge_pg",
    default=None,
)


@contextlib.contextmanager
def bridge_pg(pg: Any, *, publisher_global_rank: int):
    """Expose a bridge process group to patched DTensor redistribution code."""

    token = _BRIDGE_PG_VAR.set((pg, publisher_global_rank))
    try:
        yield
    finally:
        _BRIDGE_PG_VAR.reset(token)


def _install_bridge_pg_provider() -> None:
    try:
        import torch.distributed.tensor._redistribute as redistribute_module
    except ImportError:
        return
    if hasattr(redistribute_module, "_fluidft_bridge_pg_provider"):
        redistribute_module._fluidft_bridge_pg_provider = lambda: _BRIDGE_PG_VAR.get()


_install_bridge_pg_provider()


def backend_features() -> set[str]:
    features = {"dtensor_tp_reshard", "shard_map_metadata"}
    if torchcomms_available():
        features.add("torchcomms_transport")
    return features


def torchcomms_available() -> bool:
    try:
        import torch.distributed.distributed_c10d as c10d

        return bool(getattr(c10d, "_TORCHCOMM_AVAILABLE", False))
    except Exception:
        return False


def selected_transport(requested: str = "auto") -> str:
    value = (requested or "auto").lower()
    if value == "torchcomms":
        if not torchcomms_available():
            raise RuntimeError("TorchComms transport requested but torchcomms is not installed")
        return "torchcomms"
    if value == "c10d":
        return "c10d"
    if value != "auto":
        raise ValueError(f"unknown FluidFT recovery transport: {requested}")
    env = os.environ.get("FLUIDFT_RECOVERY_TRANSPORT", "auto").lower()
    if env in {"c10d", "torchcomms"}:
        return selected_transport(env)
    return "torchcomms" if torchcomms_available() and os.environ.get("TORCH_DISTRIBUTED_USE_TORCHCOMMS") else "c10d"


def shard_map_from_state(
    state: LayoutState,
    *,
    axis_name: str = "tp",
    sharded_dim: int = 0,
    mesh: MeshSpec | None = None,
    epoch: int | None = None,
) -> ShardMap:
    mesh = mesh or state.mesh
    if axis_name not in mesh.axis_names:
        return ShardMap(epoch=state.epoch if epoch is None else int(epoch))
    axis_index = mesh.axis_names.index(axis_name)
    axis_size = mesh.shape[axis_index]
    axis_types = _axis_types(state, mesh)
    coords = _mesh_coordinates(mesh)
    shards: list[ShardIdentity] = []
    for region in state.regions.values():
        if not isinstance(region, StateRegion):
            continue
        if str(region.kind) not in {
            RegionKind.PARAM.value,
            RegionKind.OPTIMIZER.value,
            RegionKind.BUFFER.value,
            "RegionKind.PARAM",
            "RegionKind.OPTIMIZER",
            "RegionKind.BUFFER",
        }:
            continue
        if not region.shape:
            continue
        dim = _safe_dim(sharded_dim, region.shape)
        sizes = _shard_sizes(region.shape[dim], axis_size)
        offsets = _shard_offsets(sizes)
        for axis_rank in range(axis_size):
            owner_ranks = tuple(
                int(device_id)
                for device_id, coord in coords.items()
                if coord[axis_index] == axis_rank and str(device_id).isdigit()
            )
            shard_offsets = [0] * len(region.shape)
            shard_shape = list(region.shape)
            shard_offsets[dim] = offsets[axis_rank]
            shard_shape[dim] = sizes[axis_rank]
            shards.append(
                ShardIdentity(
                    logical_tensor_id=region.fqn or region.id,
                    region_id=region.id,
                    fqn=region.fqn,
                    global_shape=tuple(int(v) for v in region.shape),
                    dtype=region.dtype,
                    placement=(f"Shard({dim})",),
                    mesh_name=mesh.name,
                    mesh_axis_names=mesh.axis_names,
                    mesh_axis_types=axis_types,
                    mesh_shape=mesh.shape,
                    shard_offsets=tuple(shard_offsets),
                    shard_shape=tuple(shard_shape),
                    owner_ranks=owner_ranks,
                    version=region.version,
                    optimizer_slot_for=_optimizer_slot_for(region),
                )
            )
    return ShardMap(epoch=state.epoch if epoch is None else int(epoch), shards=tuple(shards))


def plan_tp_reshard(
    state: LayoutState,
    target_state: LayoutState,
    *,
    axis_name: str = "tp",
    sharded_dim: int = 0,
    failed_ranks: set[int] | frozenset[int] = frozenset(),
) -> ShardTransferPlan:
    source_map = merged_shard_map(state, axis_name=axis_name, sharded_dim=sharded_dim)
    target_map = shard_map_from_state(
        target_state,
        axis_name=axis_name,
        sharded_dim=sharded_dim,
        epoch=target_state.epoch,
    )
    return source_map.plan_transfer_to(
        target_map,
        failed_ranks=failed_ranks,
        checkpoint_available=target_state.checkpoints.latest_committed() is not None,
    )


def merged_shard_map(
    state: LayoutState,
    *,
    axis_name: str = "tp",
    sharded_dim: int = 0,
) -> ShardMap:
    existing: list[ShardIdentity] = []
    for shard_map in state.shard_maps.values():
        existing.extend(shard_map.shards)
    if existing:
        return ShardMap(epoch=state.epoch, shards=tuple(existing))
    return shard_map_from_state(state, axis_name=axis_name, sharded_dim=sharded_dim)


def attach_current_shard_map(
    state: LayoutState,
    *,
    axis_name: str = "tp",
    sharded_dim: int = 0,
) -> LayoutState:
    shard_map = shard_map_from_state(state, axis_name=axis_name, sharded_dim=sharded_dim)
    return replace(
        state,
        shard_maps={**state.shard_maps, axis_name: shard_map},
        metadata={**state.metadata, "shard_map": shard_map.as_dict()},
    )


def build_device_mesh(
    *,
    mesh_shape: tuple[int, ...],
    mesh_dim_names: tuple[str, ...],
    mesh_dim_types: tuple[str, ...] | None = None,
    device_type: str | None = None,
):
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    device_type = device_type or ("cuda" if torch.cuda.is_available() else "cpu")
    if not (dist.is_available() and dist.is_initialized()):
        count = 1
        for size in mesh_shape:
            count *= int(size)
        if count > 1:
            return {
                "mesh_shape": tuple(mesh_shape),
                "mesh_dim_names": tuple(mesh_dim_names),
                "mesh_dim_types": tuple(mesh_dim_types or ()),
                "device_type": device_type,
                "deferred": True,
            }
    try:
        return init_device_mesh(
            device_type,
            mesh_shape,
            mesh_dim_names=mesh_dim_names,
            mesh_dim_types=tuple(str(v).lower() for v in mesh_dim_types) if mesh_dim_types else None,
        )
    except TypeError:
        return init_device_mesh(device_type, mesh_shape, mesh_dim_names=mesh_dim_names)


def reshard_dtensor_object(
    obj: Any,
    *,
    target_mesh: Any,
    target_placements: Any,
    bridge_pg: Any = None,
    publisher_global_rank: int = 0,
) -> Any:
    if not hasattr(obj, "redistribute"):
        raise TypeError("reshard_dtensor_object requires a DTensor-like object with redistribute()")
    with _bridge_pg(bridge_pg, publisher_global_rank=publisher_global_rank):
        try:
            return obj.redistribute(device_mesh=target_mesh, placements=target_placements)
        except TypeError:
            return obj.redistribute(target_mesh, target_placements)


def validate_shard_map(
    shard_map: ShardMap,
    *,
    require_owners: bool = True,
) -> dict[str, Any]:
    missing_owners = [
        shard.logical_tensor_id
        for shard in shard_map.shards
        if require_owners and not shard.owner_ranks
    ]
    regions = shard_map.target_regions()
    ok = not missing_owners
    return {
        "ok": ok,
        "epoch": shard_map.epoch,
        "regions": list(regions),
        "num_shards": len(shard_map.shards),
        "missing_owners": missing_owners,
        "bytes": sum(shard.byte_size_estimate for shard in shard_map.shards),
    }


@contextlib.contextmanager
def _bridge_pg(pg: Any, *, publisher_global_rank: int):
    if pg is None:
        yield
        return
    with bridge_pg(pg, publisher_global_rank=publisher_global_rank):
        yield


def execute_live_reshard(
    objects: dict[str, Any],
    *,
    target_mesh: Any = None,
    target_placements: Any = None,
    transfer_plan: dict[str, Any] | None = None,
    bridge_pg: Any = None,
    publisher_global_rank: int = 0,
    **_unused: Any,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    dtensors = dict(objects.get("dtensors", {}) or {})
    if not dtensors:
        raise RuntimeError("live DTensor reshard requires registered DTensor objects")
    if target_mesh is None or target_placements is None:
        raise RuntimeError("live DTensor reshard requires target_mesh and target_placements")
    updated = {}
    for name, value in dtensors.items():
        updated[name] = reshard_dtensor_object(
            value,
            target_mesh=target_mesh,
            target_placements=target_placements,
            bridge_pg=bridge_pg,
            publisher_global_rank=publisher_global_rank,
        )
    objects["dtensors"] = updated
    return {
        "status": "applied",
        "num_dtensors": len(updated),
        "wall_s": time.perf_counter() - t0,
        "transfer_plan": transfer_plan or {},
    }


def _mesh_coordinates(mesh: MeshSpec) -> dict[str, tuple[int, ...]]:
    coordinates: dict[str, tuple[int, ...]] = {}
    shape = mesh.shape
    for linear_index, device_id in enumerate(mesh.device_ids):
        remaining = linear_index
        reversed_coords: list[int] = []
        for size in reversed(shape):
            reversed_coords.append(remaining % size)
            remaining //= size
        coordinates[str(device_id)] = tuple(reversed(reversed_coords))
    return coordinates


def _axis_types(state: LayoutState, mesh: MeshSpec) -> tuple[str, ...]:
    explicit = state.metadata.get("mesh_axis_types")
    if explicit:
        return tuple(str(v) for v in explicit)
    by_axis: dict[str, str] = {}
    for realization in state.realizations:
        axis_type = {
            "data_parallel": "Replicated",
            "tensor_parallel": "Sharded",
            "fsdp": "Sharded",
            "hsdp": "Sharded",
            "pipeline_parallel": "Staged",
            "context_parallel": "Sharded",
            "expert_parallel": "Sharded",
        }.get(realization.kind, realization.kind)
        for axis in realization.axes:
            by_axis[str(axis)] = axis_type
    return tuple(by_axis.get(axis, "Replicated") for axis in mesh.axis_names)


def _safe_dim(dim: int, shape: tuple[int, ...]) -> int:
    if not shape:
        return 0
    if dim < 0:
        dim += len(shape)
    return max(0, min(int(dim), len(shape) - 1))


def _shard_sizes(total: int, parts: int) -> tuple[int, ...]:
    if parts <= 0:
        raise ValueError("parts must be positive")
    base, extra = divmod(int(total), int(parts))
    return tuple(base + (1 if idx < extra else 0) for idx in range(parts))


def _shard_offsets(sizes: tuple[int, ...]) -> tuple[int, ...]:
    out: list[int] = []
    offset = 0
    for size in sizes:
        out.append(offset)
        offset += size
    return tuple(out)


def _optimizer_slot_for(region: StateRegion) -> str | None:
    if str(region.kind) not in {RegionKind.OPTIMIZER.value, "RegionKind.OPTIMIZER"}:
        return None
    fqn = region.fqn or ""
    if "." not in fqn:
        return None
    return fqn.rsplit(".", 1)[0]


__all__ = [
    "attach_current_shard_map",
    "backend_features",
    "build_device_mesh",
    "execute_live_reshard",
    "merged_shard_map",
    "plan_tp_reshard",
    "selected_transport",
    "shard_map_from_state",
    "torchcomms_available",
    "validate_shard_map",
]
