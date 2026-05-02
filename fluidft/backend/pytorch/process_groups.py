"""Deterministic process-group spec helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from fluidft.core.state import ProcessGroupSpec, ReplicaLayout


def ordered_group_specs(groups: list[ProcessGroupSpec]) -> tuple[ProcessGroupSpec, ...]:
    return tuple(sorted(groups, key=lambda g: (g.epoch, g.creation_order, g.id)))


def build_replica_specs(
    replicas: dict[str, ReplicaLayout],
    *,
    epoch: int,
    transport: str = "auto",
    backend: str = "nccl",
) -> tuple[ProcessGroupSpec, ...]:
    """One TP group per ReplicaLayout, sized by that replica's tp_degree."""
    out: list[ProcessGroupSpec] = []
    for idx, replica_id in enumerate(sorted(replicas)):
        layout = replicas[replica_id]
        if layout.status == "dropped":
            continue
        members = tuple(int(r) for r in layout.ranks[: layout.tp_degree])
        out.append(
            ProcessGroupSpec(
                id=f"tp:{epoch}:{replica_id}",
                members=members,
                backend=backend,
                purpose="tensor_parallel",
                epoch=int(epoch),
                creation_order=idx,
                transport=transport,  # type: ignore[arg-type]
            )
        )
    return ordered_group_specs(out)


def activate_in_global_order(
    specs: tuple[ProcessGroupSpec, ...],
    *,
    backend_default: str = "nccl",
) -> dict[str, Any]:
    """Create every group on every rank in deterministic order.

    Implements `liverecovery.md` §15: PyTorch requires global participation
    for `dist.new_group` even from non-members. We sort by (epoch,
    creation_order, id) and have every rank call `new_group` in that order.
    """
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        raise RuntimeError("torch.distributed is not initialized")
    handles: dict[str, Any] = {}
    for spec in ordered_group_specs(list(specs)):
        try:
            handles[spec.id] = dist.new_group(
                ranks=list(spec.members),
                backend=spec.backend or backend_default,
            )
        except Exception as exc:
            raise RuntimeError(f"new_group failed for {spec.id}: {exc}") from exc
    return handles


@dataclass
class ProcessGroupManager:
    allow_live_rebuild: bool = False
    prepared: tuple[ProcessGroupSpec, ...] = ()
    handles: dict[str, Any] = field(default_factory=dict)
    survivors: tuple[int, ...] | None = None
    failed_ranks: tuple[int, ...] = ()
    old_process_group: Any = None
    force_shutdown_timeout_s: float = 2.0
    last_force_shutdown: dict[str, Any] | None = None

    def build_specs(
        self,
        *,
        epoch: int,
        groups: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    ) -> tuple[ProcessGroupSpec, ...]:
        specs = [
            ProcessGroupSpec(
                id=str(group["id"]),
                members=tuple(int(member) for member in group.get("members", ())),
                backend=str(group.get("backend", "nccl")),
                purpose=str(group.get("purpose", "data")),
                epoch=int(group.get("epoch", epoch)),
                creation_order=int(group.get("creation_order", idx)),
                transport=str(group.get("transport", "auto")),  # type: ignore[arg-type]
            )
            for idx, group in enumerate(groups)
        ]
        return self.prepare(specs)

    def prepare(self, specs: list[ProcessGroupSpec] | tuple[ProcessGroupSpec, ...]) -> tuple[ProcessGroupSpec, ...]:
        ordered = ordered_group_specs(list(specs))
        _validate_specs(ordered)
        self.prepared = ordered
        return ordered

    def activate(
        self,
        specs: list[ProcessGroupSpec] | tuple[ProcessGroupSpec, ...] | None = None,
        *,
        survivors: list[int] | tuple[int, ...] | None = None,
        failed_ranks: list[int] | tuple[int, ...] | None = None,
        old_process_group: Any = None,
    ) -> dict[str, Any]:
        ordered = self.prepare(tuple(specs) if specs is not None else self.prepared)
        if not self.allow_live_rebuild:
            raise RuntimeError("live process-group rebuild is disabled")
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()):
            raise RuntimeError("torch.distributed is not initialized")
        survivor_tuple = (
            tuple(int(rank) for rank in survivors)
            if survivors is not None
            else self.survivors
        )
        failed_tuple = (
            tuple(int(rank) for rank in failed_ranks)
            if failed_ranks is not None
            else self.failed_ranks
        )
        if survivor_tuple is None and failed_tuple:
            from fluidft.runtime.rendezvous import current_survivors

            survivor_tuple = current_survivors(failed_ranks=failed_tuple)
        if survivor_tuple is not None:
            if len(survivor_tuple) <= 1:
                try:
                    from torch.distributed.distributed_c10d import _abort_process_group

                    _abort_process_group()
                    shutdown = {
                        "status": "applied",
                        "method": "distributed_c10d._abort_process_group",
                    }
                except Exception as exc:
                    from fluidft.runtime.rendezvous import force_shutdown_process_group

                    shutdown = force_shutdown_process_group(
                        old_process_group if old_process_group is not None else self.old_process_group,
                        timeout_s=self.force_shutdown_timeout_s,
                    )
                    shutdown.setdefault("fallback_reason", repr(exc))
                self.last_force_shutdown = shutdown
                self.handles.clear()
                return {}
            from fluidft.runtime.rendezvous import force_shutdown_process_group

            shutdown = force_shutdown_process_group(
                old_process_group if old_process_group is not None else self.old_process_group,
                timeout_s=self.force_shutdown_timeout_s,
            )
            self.last_force_shutdown = shutdown
        for spec in ordered:
            _select_transport(spec.transport)
            if survivor_tuple is not None and not set(spec.members).issubset(set(survivor_tuple)):
                continue
            self.handles[spec.id] = dist.new_group(
                ranks=list(spec.members),
                backend=spec.backend,
            )
        return dict(self.handles)


def _select_transport(transport: str) -> str:
    from fluidft.backend.pytorch.dtensor_tp import selected_transport

    selected = selected_transport(transport)
    if selected == "torchcomms":
        try:
            import torch.distributed.config as dist_config

            dist_config.use_torchcomms = True
        except Exception as exc:
            raise RuntimeError("TorchComms transport selected but torch.distributed.config is unavailable") from exc
    return selected


def _validate_specs(specs: tuple[ProcessGroupSpec, ...]) -> None:
    seen_ids: set[str] = set()
    for spec in specs:
        if spec.id in seen_ids:
            raise ValueError(f"duplicate process group id: {spec.id}")
        seen_ids.add(spec.id)
        if len(set(spec.members)) != len(spec.members):
            raise ValueError(f"duplicate members in process group {spec.id}")


__all__ = [
    "ProcessGroupManager",
    "activate_in_global_order",
    "build_replica_specs",
    "ordered_group_specs",
]
