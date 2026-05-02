"""FluidFT recovery seam (experimental).

Lets a process register a callback that fires synchronously when the NCCL
watchdog detects a collective exception, *before* PyTorch aborts the
communicator and propagates the exception to Python. The callback can
return ``HandledMode.SWALLOW`` to skip the abort and let the caller drive
recovery (e.g. via a peer broadcast on a fresh process group).

Example::

    import torch.distributed._fluidft as ft

    def _on_collective_error(pg_desc, seq):
        # signal supervisor, mark surviving ranks, etc.
        recovery_signal.set()
        return ft.HandledMode.SWALLOW

    ft.set_exception_callback(_on_collective_error)

The callback runs on the watchdog thread. Acquiring the GIL is safe but
blocking on Python work that itself needs the GIL is not. Keep the
callback short; dispatch heavy work to a separate thread.
"""

from torch._C._distributed_c10d import (
    _FluidftHandledMode as HandledMode,
    _fluidft_set_exception_callback,
    _fluidft_clear_exception_callback,
    _fluidft_set_reducer_bucket_callback,
    _fluidft_clear_reducer_bucket_callback,
)
from torch.distributed.tensor._redistribute import (
    _fluidft_set_bridge_pg_provider,
    _fluidft_clear_bridge_pg_provider,
)

__all__ = [
    "HandledMode",
    "set_exception_callback",
    "clear_exception_callback",
    "set_reducer_bucket_callback",
    "clear_reducer_bucket_callback",
    "set_bridge_pg_provider",
    "clear_bridge_pg_provider",
    "force_shutdown_process_group",
    "reshard_dtensor",
    "reshard_dtensors_batched",
]


def set_exception_callback(callback):
    """Register a callback fired on every NCCL collective exception.

    Signature: ``callback(process_group_desc: str, seq: int) -> HandledMode | bool``.
    Returning ``HandledMode.SWALLOW`` (or ``True``) skips the abort+throw.
    """
    _fluidft_set_exception_callback(callback)


def clear_exception_callback():
    _fluidft_clear_exception_callback()


def set_reducer_bucket_callback(callback):
    """Register a callback fired on every DDP bucket all-reduce launch.

    Signature: ``callback(bucket_index: int, bucket_count: int) -> None``.
    Useful for boundary tracking.
    """
    _fluidft_set_reducer_bucket_callback(callback)


def clear_reducer_bucket_callback():
    _fluidft_clear_reducer_bucket_callback()


def set_bridge_pg_provider(provider):
    """Register a provider for the cross-mesh "grow" redistribute path.

    ``provider`` is a zero-arg callable returning ``(bridge_pg, publisher_global_rank)``
    or ``None``. ``bridge_pg`` must be a ProcessGroup spanning the union of
    source and destination mesh ranks; ``publisher_global_rank`` is the global
    rank of a process that already holds (or can materialize) the full tensor
    and will broadcast it to ranks newly entering the mesh.
    """
    _fluidft_set_bridge_pg_provider(provider)


def clear_bridge_pg_provider():
    _fluidft_clear_bridge_pg_provider()


def force_shutdown_process_group(pg=None, *, timeout_s=2.0):
    """Best-effort shutdown hook for FluidFT in-process recovery.

    Newer rebuilt FluidFT PyTorch wheels may provide a native
    ``_fluidft_force_shutdown`` binding.  When running against a wheel without
    that binding, fall back to the existing process-group methods used by
    ``destroy_process_group``.
    """
    import torch.distributed as dist
    try:
        from torch._C import _distributed_c10d as c10d
        native = getattr(c10d, "_fluidft_force_shutdown", None)
        if native is not None:
            if pg is None and dist.is_available() and dist.is_initialized():
                pg = dist.group.WORLD
            return native(pg, timeout_s)
    except Exception:
        pass

    if pg is None and dist.is_available() and dist.is_initialized():
        pg = dist.group.WORLD
    if pg is None:
        return {"status": "skipped", "reason": "no_process_group"}
    for name in ("_fluidft_force_shutdown", "abort", "shutdown"):
        method = getattr(pg, name, None)
        if method is None:
            continue
        try:
            try:
                method(timeout_s=timeout_s)
            except TypeError:
                method()
            return {"status": "applied", "method": name}
        except Exception as exc:
            return {"status": "failed", "method": name, "error": repr(exc)}
    return {"status": "skipped", "reason": "no_shutdown_method"}


def reshard_dtensor(dtensor, target_mesh, target_placements):
    """Redistribute a DTensor onto a *different* DeviceMesh.

    Wraps the cross-mesh path enabled by FluidFT's redistribute extension.
    Equivalent to ``dtensor.redistribute(device_mesh=target_mesh, placements=target_placements)``
    but documents the intent (online resharding for recovery) and validates
    that the bridge-PG provider is registered when the target mesh introduces
    new ranks.
    """
    import torch.distributed.tensor as dt
    from torch.distributed.tensor._redistribute import _fluidft_get_bridge_pg

    if not isinstance(dtensor, dt.DTensor):
        raise TypeError(f"reshard_dtensor expects DTensor, got {type(dtensor)}")

    src_ranks = set(int(r) for r in dtensor.device_mesh.mesh.flatten().tolist())
    dst_ranks = set(int(r) for r in target_mesh.mesh.flatten().tolist())
    if not dst_ranks.issubset(src_ranks) and _fluidft_get_bridge_pg() is None:
        raise RuntimeError(
            "reshard_dtensor: target mesh contains new ranks "
            f"{sorted(dst_ranks - src_ranks)} but no bridge-PG provider is "
            "registered. Call torch.distributed._fluidft.set_bridge_pg_provider(...) first."
        )
    return dtensor.redistribute(device_mesh=target_mesh, placements=target_placements)


def reshard_dtensors_batched(dtensors, target_mesh, target_placements):
    """Coalesced cross-mesh reshard of multiple DTensors.

    Equivalent in observable behavior to::

        [reshard_dtensor(d, target_mesh, pl) for d, pl in zip(...)]

    but for the GROW path (target mesh contains ranks not in source mesh) it
    issues ONE NCCL bridge broadcast per dtype instead of one per tensor.
    Per-tensor NCCL launch overhead is the dominant cost when recovering
    many small/medium state tensors (param + Adam moments × N layers), so
    this typically delivers a large speedup over per-tensor reshard.

    All input DTensors must share the same source DeviceMesh.

    Args:
        dtensors: list of DTensors to reshard.
        target_mesh: destination DeviceMesh (may grow, shrink, or replace ranks).
        target_placements: either a single ``list[Placement]`` applied to all
            tensors, or a ``list[list[Placement]]`` of per-tensor placements.

    Returns:
        A new ``list[DTensor]`` (same length and order as ``dtensors``).
    """
    import torch.distributed.tensor as dt_mod
    from torch.distributed.tensor._redistribute import (
        _fluidft_batched_cross_mesh,
        _fluidft_get_bridge_pg,
    )

    if not dtensors:
        return []
    for d in dtensors:
        if not isinstance(d, dt_mod.DTensor):
            raise TypeError(
                f"reshard_dtensors_batched expects DTensors, got {type(d)}"
            )

    src_ranks = set(int(r) for r in dtensors[0].device_mesh.mesh.flatten().tolist())
    dst_ranks = set(int(r) for r in target_mesh.mesh.flatten().tolist())
    if not dst_ranks.issubset(src_ranks) and _fluidft_get_bridge_pg() is None:
        raise RuntimeError(
            "reshard_dtensors_batched: target mesh contains new ranks "
            f"{sorted(dst_ranks - src_ranks)} but no bridge-PG provider is "
            "registered. Call torch.distributed._fluidft.set_bridge_pg_provider(...) first."
        )

    if (
        target_placements
        and not isinstance(target_placements[0], (list, tuple))
    ):
        per_tensor = [list(target_placements) for _ in dtensors]
    else:
        if len(target_placements) != len(dtensors):
            raise ValueError(
                "per-tensor target_placements must match len(dtensors)"
            )
        per_tensor = [list(p) for p in target_placements]

    return _fluidft_batched_cross_mesh(dtensors, target_mesh, per_tensor)
