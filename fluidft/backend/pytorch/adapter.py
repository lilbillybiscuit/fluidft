"""PyTorch runtime adapter for Fluid-RLC v0.1."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from fluidft.api.policy import RecoveryPolicy
from fluidft.backend.pytorch.ddp_hooks import WeightedDDPState, install_weighted_hook
from fluidft.backend.pytorch.sampler import FluidDistributedSampler


@dataclass
class PreparedDDP:
    model: Any
    optimizer: Any
    scheduler: Any
    loader: Any
    sampler: Any
    ddp_state: WeightedDDPState

    def as_tuple(self):
        return self.model, self.optimizer, self.scheduler, self.loader


class PyTorchBackendAdapter:
    executable_actions = {"rebalance_work", "bypass_unit", "restore_checkpoint"}

    def __init__(self, policy: RecoveryPolicy | None = None, session: Any | None = None) -> None:
        self.policy = policy or RecoveryPolicy()
        self.session = session

    @property
    def backend_features(self) -> set[str]:
        features = {"weighted_ddp_hook", "dcp_restore"}
        if os.environ.get("FLUIDFT_ALLOW_LIVE_GROUP_REBUILD") == "1":
            features.add("live_group_rebuild")
        return features

    def prepare_ddp(
        self,
        *,
        model: Any,
        optimizer: Any,
        scheduler: Any = None,
        dataset: Any = None,
        dataloader: Any = None,
        batch_size: int | None = None,
    ) -> PreparedDDP:
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP
        from torch.utils.data import DataLoader

        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        if self.session is not None:
            self.session._objects["world_size"] = world_size

        ddp_model = model
        pg = None
        if dist.is_available() and dist.is_initialized():
            pg = dist.group.WORLD
            device_ids = None
            try:
                import torch

                if torch.cuda.is_available():
                    device_ids = [local_rank]
            except Exception:
                device_ids = None
            ddp_model = DDP(model, device_ids=device_ids, process_group=pg)

        ddp_state = WeightedDDPState(
            process_group=pg,
            rank_to_weight={r: 1.0 for r in range(world_size)},
            local_rank=rank,
        )
        if hasattr(ddp_model, "register_comm_hook") and pg is not None:
            install_weighted_hook(ddp_model, ddp_state)

        sampler = None
        loader = dataloader
        if dataloader is None and dataset is not None:
            sampler = FluidDistributedSampler(
                dataset,
                rank=rank,
                world_size=world_size,
                global_batch=batch_size or world_size,
            )
            loader = DataLoader(dataset, batch_size=sampler.local_batch_size() or 1, sampler=sampler)

        restore = os.environ.get("FLUID_RESTORE_CHECKPOINT")
        if restore:
            from fluidft.backend.pytorch.dcp import DCPCheckpointManager

            DCPCheckpointManager(restore).restore(model=model, optimizer=optimizer, scheduler=scheduler)

        return PreparedDDP(
            model=ddp_model,
            optimizer=optimizer,
            scheduler=scheduler,
            loader=loader,
            sampler=sampler,
            ddp_state=ddp_state,
        )


__all__ = ["PreparedDDP", "PyTorchBackendAdapter"]
