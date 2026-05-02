"""Survivor rendezvous and live process-group rebuild helpers.

This module intentionally keeps the recovery-time coordination small.  The
supervisor/control plane decides which ranks survived; the ranks that remain
alive call into this module to retire the failed NCCL process group and create
fresh survivor-only groups in deterministic order.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LiveRebuildResult:
    survivors: tuple[int, ...]
    nccl_pg: Any = None
    gloo_pg: Any = None
    used_split_group: bool = False
    force_shutdown: dict[str, Any] | None = None


def survivors_from_failed(world_size: int, failed: list[int] | tuple[int, ...] | set[int]) -> tuple[int, ...]:
    failed_set = {int(rank) for rank in failed}
    return tuple(rank for rank in range(int(world_size)) if rank not in failed_set)


def parse_rank_list(value: str | None) -> tuple[int, ...]:
    if not value:
        return ()
    out: list[int] = []
    for item in value.replace(";", ",").split(","):
        item = item.strip()
        if item:
            out.append(int(item))
    return tuple(out)


def current_survivors(*, failed_ranks: tuple[int, ...] = (), world_size: int | None = None) -> tuple[int, ...]:
    explicit = parse_rank_list(os.environ.get("FLUIDFT_SURVIVORS"))
    if explicit:
        return explicit
    failed = failed_ranks or parse_rank_list(os.environ.get("FLUIDFT_FAILED_RANKS"))
    size = int(world_size if world_size is not None else os.environ.get("WORLD_SIZE", "1"))
    return survivors_from_failed(size, failed)


def force_shutdown_process_group(pg: Any = None, *, timeout_s: float = 2.0) -> dict[str, Any]:
    """Best-effort bounded shutdown of a poisoned process group.

    A rebuilt vendored PyTorch can provide ``torch.distributed._fluidft``'s
    native ``force_shutdown_process_group`` binding.  Until that wheel is in
    use, this helper falls back to the public process-group ``shutdown``/``abort``
    methods where available and reports what happened.
    """

    started = time.perf_counter()
    if pg is None:
        try:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                pg = dist.group.WORLD
        except Exception:
            pg = None
    if pg is None:
        return {"status": "skipped", "reason": "no_process_group", "wall_s": 0.0}

    try:
        import torch.distributed._fluidft as ft

        native = getattr(ft, "force_shutdown_process_group", None)
        if callable(native) and native is not force_shutdown_process_group:
            result = native(pg, timeout_s=timeout_s)
            if isinstance(result, dict):
                result = dict(result)
                result.setdefault("wall_s", time.perf_counter() - started)
                return result
            return {
                "status": "applied",
                "method": "torch.distributed._fluidft.force_shutdown_process_group",
                "wall_s": time.perf_counter() - started,
            }
    except Exception as exc:
        native_error = repr(exc)
    else:
        native_error = None

    for method_name in ("_fluidft_force_shutdown", "abort", "shutdown"):
        method = getattr(pg, method_name, None)
        if method is None:
            continue
        try:
            try:
                method(timeout_s=timeout_s)
            except TypeError:
                method()
            return {
                "status": "applied",
                "method": method_name,
                "native_error": native_error,
                "wall_s": time.perf_counter() - started,
            }
        except Exception as exc:
            return {
                "status": "failed",
                "method": method_name,
                "error": repr(exc),
                "native_error": native_error,
                "wall_s": time.perf_counter() - started,
            }
    return {
        "status": "skipped",
        "reason": "no_shutdown_method",
        "native_error": native_error,
        "wall_s": time.perf_counter() - started,
    }


def live_rebuild(
    survivors: list[int] | tuple[int, ...],
    *,
    old_pg: Any = None,
    create_gloo: bool = True,
    create_nccl: bool = True,
    gloo_backend: str = "gloo",
    nccl_backend: str = "nccl",
    timeout_s: float = 2.0,
    prefer_split_group: bool = True,
) -> LiveRebuildResult:
    """Create survivor-only control and compute process groups.

    Every surviving rank must call this function with the same ``survivors``
    sequence and in the same global ordering relative to other group creation.
    """

    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        raise RuntimeError("torch.distributed is not initialized")
    survivor_tuple = tuple(int(rank) for rank in survivors)
    shutdown = force_shutdown_process_group(old_pg, timeout_s=timeout_s)

    # ``use_local_synchronization=True`` (PyTorch >= 2.4) makes
    # ``dist.new_group`` collective only over ``ranks`` rather than over
    # the parent group. After an abort the parent group has at least one
    # dead rank, so the default "collective on parent" semantics would
    # deadlock waiting for the corpse. We try the local-sync path first
    # and fall back to plain ``new_group`` if the running PyTorch does
    # not accept the kwarg.
    def _new_group(backend: str):
        try:
            return dist.new_group(
                ranks=list(survivor_tuple),
                backend=backend,
                use_local_synchronization=True,
            )
        except TypeError:
            return dist.new_group(ranks=list(survivor_tuple), backend=backend)

    gloo_pg = None
    if create_gloo:
        gloo_pg = _new_group(gloo_backend)

    nccl_pg = None
    used_split = False
    if create_nccl:
        if prefer_split_group and hasattr(dist, "split_group"):
            for kwargs in (
                {"parent_pg": old_pg or dist.group.WORLD, "split_ranks": list(survivor_tuple)},
                {"group": old_pg or dist.group.WORLD, "ranks": list(survivor_tuple)},
            ):
                try:
                    nccl_pg = dist.split_group(**kwargs)
                    used_split = True
                    break
                except TypeError:
                    continue
                except Exception:
                    break
        if nccl_pg is None:
            nccl_pg = _new_group(nccl_backend)

    return LiveRebuildResult(
        survivors=survivor_tuple,
        nccl_pg=nccl_pg,
        gloo_pg=gloo_pg,
        used_split_group=used_split,
        force_shutdown=shutdown,
    )


_ABORT_TRIGGER_KINDS = frozenset(
    {
        "rank_failed",
        "rank_left",
        "trainer_exited",
        "node_loss",
        "loss",
    }
)


@dataclass
class AbortMonitor:
    """Daemon thread that calls ``force_shutdown_process_group`` on rank-fail events.

    The monitor watches the control-plane event stream for any of the
    ``_ABORT_TRIGGER_KINDS`` kinds. When one fires, the survivor's main
    Python thread is typically blocked in a NCCL collective; NCCL releases
    the GIL while waiting on the kernel, so the monitor's call to
    ``force_shutdown_process_group`` lands and unblocks the collective.
    The collective then raises into Python and the surrounding boundary
    or session-level exception handler catches it and re-plans.
    """

    control_plane: Any
    world_pg_provider: Callable[[], Any]
    poll_interval_s: float = 0.1
    stop: threading.Event = None  # type: ignore[assignment]
    thread: threading.Thread | None = None
    last_seq: int = 0
    aborted_seqs: list[int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.stop is None:
            self.stop = threading.Event()
        if self.aborted_seqs is None:
            self.aborted_seqs = []

    def start(self) -> None:
        if self.thread is not None:
            return
        if os.environ.get("FLUIDFT_DISABLE_INPROCESS_RECOVERY") == "1":
            logger.info("AbortMonitor disabled via FLUIDFT_DISABLE_INPROCESS_RECOVERY")
            return
        self.thread = threading.Thread(
            target=self._loop,
            name="fluidft-abort-monitor",
            daemon=True,
        )
        self.thread.start()

    def shutdown(self, timeout_s: float = 1.0) -> None:
        self.stop.set()
        thread = self.thread
        self.thread = None
        if thread is not None:
            thread.join(timeout=timeout_s)

    def _loop(self) -> None:
        while not self.stop.wait(self.poll_interval_s):
            try:
                events = self.control_plane.events_after(self.last_seq)
            except Exception as exc:
                logger.debug("AbortMonitor events_after error: %r", exc)
                continue
            for event in events:
                seq = int(event.get("seq", 0) or 0)
                if seq > self.last_seq:
                    self.last_seq = seq
                kind = str(event.get("kind", ""))
                if kind not in _ABORT_TRIGGER_KINDS:
                    continue
                self._fire_abort(event, seq)

    def _fire_abort(self, event: dict[str, Any], seq: int) -> None:
        try:
            pg = self.world_pg_provider()
        except Exception as exc:
            logger.debug("AbortMonitor world_pg_provider error: %r", exc)
            pg = None
        result = force_shutdown_process_group(pg)
        self.aborted_seqs.append(seq)
        logger.info(
            "AbortMonitor fired on event %s/%s: shutdown=%s",
            event.get("kind"),
            seq,
            result,
        )


def install_abort_on_rank_failed(
    control_plane: Any,
    world_pg_provider: Callable[[], Any] | None = None,
    *,
    poll_interval_s: float = 0.1,
) -> AbortMonitor | None:
    """Install a daemon thread that aborts the world PG on rank-fail events.

    ``control_plane`` must expose ``events_after(seq) -> list[dict]``.
    ``world_pg_provider`` returns the current world process group; the
    default looks up ``torch.distributed.group.WORLD`` lazily so this
    helper can be called before ``init_process_group``.

    Returns the monitor (so callers can shut it down at session exit), or
    ``None`` if the control plane lacks the ``events_after`` method.
    """

    if control_plane is None or not hasattr(control_plane, "events_after"):
        return None
    if world_pg_provider is None:
        def world_pg_provider() -> Any:
            try:
                import torch.distributed as dist

                if dist.is_available() and dist.is_initialized():
                    return dist.group.WORLD
            except Exception:
                return None
            return None
    monitor = AbortMonitor(
        control_plane=control_plane,
        world_pg_provider=world_pg_provider,
        poll_interval_s=poll_interval_s,
    )
    monitor.start()
    return monitor


__all__ = [
    "AbortMonitor",
    "LiveRebuildResult",
    "current_survivors",
    "force_shutdown_process_group",
    "install_abort_on_rank_failed",
    "live_rebuild",
    "parse_rank_list",
    "survivors_from_failed",
]
