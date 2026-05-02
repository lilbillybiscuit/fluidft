"""Async DCP checkpoint adapter wrapping NVIDIA Resiliency Extensions.

Why this exists
---------------
PyTorch's ``torch.distributed.checkpoint.save`` is synchronous: every
training step blocks while the FSDP-sharded state-dict is staged from
GPU to CPU and then written to disk. For Qwen 7B sharded as FSDP=4 ×
TP=2 to local NVMe, that's ~38 s/step in our measurements — checkpoint
cost dwarfs every other recovery cost.

NVRx's ``async_ckpt`` package solves exactly this: it preloads tensors
to pinned host memory, returns control to the trainer, and runs the
``torch.distributed.checkpoint`` planner + write on a background
process. The next step's collectives can overlap with the previous
checkpoint's disk IO. We import it directly (no fork) and expose the
narrow API the trainer needs.

Usage
-----
    saver = AsyncDCPCheckpointer(ckpt_dir, thread_count=4)
    for step in range(steps):
        train_step(...)
        # non-blocking: schedules the save and returns
        saver.save({"model": model.state_dict(), "optim": optim.state_dict()})
        # at end of training, or before exit:
        saver.finalize(blocking=True)
        saver.close()
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import torch.distributed as dist


_REQUIRED_NVRX_MODULES = (
    "nvidia_resiliency_ext.checkpointing.async_ckpt.core",
    "nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async",
    "nvidia_resiliency_ext.checkpointing.async_ckpt.state_dict_saver",
)


def nvrx_available() -> bool:
    try:
        for mod in _REQUIRED_NVRX_MODULES:
            __import__(mod)
        return True
    except Exception:
        return False


class AsyncDCPCheckpointer:
    """Thin wrapper around NVRx's async DCP saver for FSDP+TP state-dicts."""

    def __init__(
        self,
        ckpt_dir: str | os.PathLike,
        *,
        thread_count: int = 2,
        coordinator_rank: int = 0,
        persistent_queue: bool = True,
    ) -> None:
        if not nvrx_available():
            raise RuntimeError(
                "nvidia-resiliency-ext is not importable. Add its src to "
                "PYTHONPATH or pip-install the package before constructing "
                "AsyncDCPCheckpointer."
            )
        from nvidia_resiliency_ext.checkpointing.async_ckpt.core import (
            AsyncCallsQueue,
        )
        from nvidia_resiliency_ext.checkpointing.async_ckpt.state_dict_saver import (
            init_checkpoint_metadata_cache,
        )

        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.thread_count = int(thread_count)
        self.coordinator_rank = int(coordinator_rank)
        self._queue = AsyncCallsQueue(persistent=persistent_queue)
        init_checkpoint_metadata_cache()
        self.last_schedule_seconds: float | None = None

    def save(self, state_dict: dict[str, Any]) -> None:
        """Schedule an async save. Returns once the GPU→pinned-host preload
        is complete; disk write continues in the background.
        """
        from nvidia_resiliency_ext.checkpointing.async_ckpt.core import AsyncRequest
        from nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async import (
            FileSystemWriterAsync,
        )
        from nvidia_resiliency_ext.checkpointing.async_ckpt.state_dict_saver import (
            save_state_dict_async_finalize,
            save_state_dict_async_plan,
        )
        from torch.distributed.checkpoint import DefaultSavePlanner

        t0 = time.time()
        writer = FileSystemWriterAsync(str(self.ckpt_dir), thread_count=self.thread_count)
        ret = save_state_dict_async_plan(
            state_dict, writer, None, self.coordinator_rank,
            planner=DefaultSavePlanner(), enable_cache=True,
        )
        save_fn, preload_fn, save_args = writer.get_save_function_and_args()

        def _finalize():
            save_state_dict_async_finalize(*ret)
            if dist.is_initialized():
                dist.barrier()

        request = AsyncRequest(
            save_fn, save_args, [_finalize],
            async_fn_kwargs={}, preload_fn=preload_fn,
        )
        self._queue.schedule_async_request(request)
        self.last_schedule_seconds = time.time() - t0

    def maybe_finalize(self) -> int:
        """Finalize any background saves that have already completed.
        Returns the number of finalised saves.
        """
        return self._queue.maybe_finalize_async_calls(blocking=False, no_dist=False)

    def finalize(self, blocking: bool = True) -> None:
        self._queue.maybe_finalize_async_calls(blocking=blocking, no_dist=False)

    def close(self) -> None:
        if self._queue is not None:
            self._queue.close()

    def __del__(self):  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass
