"""A small FluidFT-aware wrapper around PyTorch DistributedDataParallel."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP


class FluidDDP(nn.Module):
    """DDP for the currently-active FluidFT process group.

    The wrapper deliberately keeps responsibilities narrow: PyTorch DDP still
    owns gradient synchronization. FluidFT owns topology changes. After a
    FluidFT transition updates ``backend.active_pg`` / ``active_ranks``, call
    ``refresh()`` before the next forward pass to rebuild DDP on survivors.
    """

    def __init__(self, module: nn.Module, *, backend: Any, device_ids=None):
        super().__init__()
        self.module = module
        self.backend = backend
        self.device_ids = device_ids
        self._wrapped_pg = None
        self._ddp: DDP | nn.Module | None = None
        self.refresh()

    @property
    def active(self) -> bool:
        if not dist.is_available() or not dist.is_initialized():
            return True
        rank = dist.get_rank()
        return rank in set(self.backend.active_ranks)

    @property
    def ddp(self) -> DDP | nn.Module:
        if self._ddp is None:
            self.refresh()
        assert self._ddp is not None
        return self._ddp

    def refresh(self) -> bool:
        """Rebuild DDP if FluidFT changed the active process group.

        Returns ``True`` when this rank is active and can keep training.
        Dropped ranks return ``False`` and should leave the training loop.
        """
        if not self.active:
            self._ddp = None
            self._wrapped_pg = None
            return False

        pg = self.backend.active_pg
        if self._ddp is not None and self._wrapped_pg is pg:
            return True

        self._wrapped_pg = pg
        if dist.is_available() and dist.is_initialized():
            self._ddp = DDP(
                self.module,
                device_ids=self.device_ids,
                process_group=pg,
            )
        else:
            self._ddp = self.module
        return True

    def forward(self, *args, **kwargs):
        if not self.refresh():
            raise RuntimeError("this rank is no longer active in the FluidFT group")
        return self.ddp(*args, **kwargs)


__all__ = ["FluidDDP"]
