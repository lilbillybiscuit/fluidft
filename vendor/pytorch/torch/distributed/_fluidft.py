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
    "reshard_dtensor",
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
