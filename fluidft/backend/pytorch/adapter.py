"""PyTorch runtime adapter for Fluid-RLC v0.1."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from fluidft.api.policy import RecoveryPolicy
from fluidft.backend.pytorch.ddp_hooks import WeightedDDPState, install_weighted_hook
from fluidft.backend.pytorch.sampler import FluidDistributedSampler
from fluidft.core.state import (
    AxisSpec,
    Device,
    LayoutState,
    MeshSpec,
    Organization,
    RealizationSpec,
    RecoverySource,
    RegionKind,
    SourceTable,
    StateRegion,
    StorageRef,
)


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

        if self.session is not None:
            self.session._objects["sampler"] = sampler
            self.session.state = self._capture_state(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                sampler=sampler,
                world_size=world_size,
            )
            self.session.solver = self.session.solver or None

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

    def _capture_state(
        self,
        *,
        model: Any,
        optimizer: Any,
        scheduler: Any,
        sampler: Any,
        world_size: int,
    ) -> LayoutState:
        devices = {
            str(rank): Device(
                id=str(rank),
                node_id=os.environ.get(f"FLUID_NODE_{rank}", "localhost"),
                type="cuda" if _cuda_available() else "cpu",
                global_rank=rank,
                local_rank=rank,
                memory_bytes=0,
            )
            for rank in range(world_size)
        }
        mesh = getattr(self.session, "_objects", {}).get("mesh") if self.session is not None else None
        if not isinstance(mesh, MeshSpec):
            mesh = MeshSpec(
                name="train",
                axes=(AxisSpec("dp", world_size, min_size=1),),
                device_ids=tuple(devices),
            )
        realizations = tuple(
            _spec_from_realization(item)
            for item in getattr(self.session, "_objects", {}).get("realizations", ())
        ) or (RealizationSpec("dp0", "data_parallel", ("dp",)),)

        regions: dict[str, StateRegion] = {}
        for name, param in _named_tensors(model, "named_parameters"):
            regions[f"param.{name}"] = StateRegion(
                id=f"param.{name}",
                kind=RegionKind.PARAM,
                criticality=_preserve_value(self.policy.preserve.get("params", "exact")),
                fqn=name,
                shape=tuple(getattr(param, "shape", ())),
                dtype=str(getattr(param, "dtype", "")) or None,
            )
        for name, buffer in _named_tensors(model, "named_buffers"):
            regions[f"buffer.{name}"] = StateRegion(
                id=f"buffer.{name}",
                kind=RegionKind.BUFFER,
                criticality=_preserve_value(self.policy.preserve.get("buffers", "exact")),
                fqn=name,
                shape=tuple(getattr(buffer, "shape", ())),
                dtype=str(getattr(buffer, "dtype", "")) or None,
            )
        for idx, group in enumerate(getattr(optimizer, "param_groups", []) or []):
            regions[f"optimizer.param_group.{idx}"] = StateRegion(
                id=f"optimizer.param_group.{idx}",
                kind=RegionKind.OPTIMIZER,
                criticality=_preserve_value(self.policy.preserve.get("optimizer", "exact")),
                fqn=f"param_group.{idx}",
            )
        if scheduler is not None:
            regions["scheduler.state"] = StateRegion(
                id="scheduler.state",
                kind=RegionKind.SCHEDULER,
                criticality=_preserve_value(self.policy.preserve.get("scheduler", "exact")),
                fqn=type(scheduler).__name__,
            )
        regions["rng.cpu"] = StateRegion("rng.cpu", RegionKind.RNG, _preserve_value(self.policy.preserve.get("rng", "replayable")))
        if sampler is not None:
            regions["sampler.cursor"] = StateRegion(
                "sampler.cursor",
                RegionKind.SAMPLER,
                _preserve_value(self.policy.preserve.get("sampler", "replayable")),
            )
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
            organization=Organization(meshes={mesh.name: mesh}),
            realizations=realizations,
            regions=regions,
            sources=sources,
            policy=self.policy,
        )


def _named_tensors(model: Any, method: str):
    fn = getattr(model, method, None)
    if fn is None:
        return ()
    try:
        return tuple(fn())
    except Exception:
        return ()


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _preserve_value(value: Any) -> str:
    return str(getattr(value, "value", value))


def _spec_from_realization(realization: Any) -> RealizationSpec:
    return RealizationSpec(
        name=str(getattr(realization, "name", getattr(realization, "kind", "custom"))),
        kind=str(getattr(realization, "kind", getattr(realization, "name", "custom"))),
        axes=tuple(getattr(realization, "axes", ())),
        params=dict(getattr(realization, "params", {}) or {}),
        backend=str(getattr(realization, "backend", "pytorch")),
    )


__all__ = ["PreparedDDP", "PyTorchBackendAdapter"]
