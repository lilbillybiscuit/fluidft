"""PyTorch runtime adapter for FluidFT v0.1."""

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
    executable_actions = {
        "rebalance_work",
        "bypass_unit",
        "restore_checkpoint",
        "reshard",
        "tp_same_shape_swap",
        "tp_reduced_shape_repair",
    }

    def __init__(self, policy: RecoveryPolicy | None = None, session: Any | None = None) -> None:
        self.policy = policy or RecoveryPolicy()
        self.session = session

    @property
    def backend_features(self) -> set[str]:
        features = {"weighted_ddp_hook", "dcp_restore"}
        # PipelineRuntime imports without GPUs (gloo is enough for the P2P
        # path), so PP live recovery is always advertised. The session's
        # `realize()` auto-binds `pipeline_runtime` when a PP realization is
        # registered; the executor's MIGRATE_PP_LAYERS / REBUILD_PIPELINE_*
        # / UPDATE_PIPELINE_RANKS handlers route through the delegators below.
        features.add("pp_live_repartition")
        features.add("pipeline_p2p")
        live_reshard_enabled = os.environ.get("FLUIDFT_LIVE_RESHARD", "0") == "1"
        if live_reshard_enabled:
            try:
                from fluidft.backend.pytorch.dtensor_tp import backend_features as _dtensor_features

                features.update(_dtensor_features())
            except Exception:
                pass
        # Live group rebuild is the default path. The vendored PyTorch fork
        # binds force_shutdown_process_group + the exception callback so the
        # AbortMonitor can unstick a hung NCCL collective on peer death and
        # the executor can safely reform survivor-only groups in-process.
        # Set FLUIDFT_DISABLE_INPROCESS_RECOVERY=1 to opt out for emergencies.
        if os.environ.get("FLUIDFT_DISABLE_INPROCESS_RECOVERY") != "1":
            features.add("live_group_rebuild")
        # Live peer-assisted TP recovery features (`liverecovery.md`). Gated
        # behind the same opt-in flag so existing FLUIDFT_LIVE_RESHARD=0 jobs
        # continue to fall through to checkpoint restore.
        if live_reshard_enabled:
            try:
                import fluidft.backend.pytorch.peer_transfer  # noqa: F401
                features.add("peer_shard_transfer")
            except Exception:
                pass
            try:
                import fluidft.backend.pytorch.heterogeneous_tp  # noqa: F401
                features.add("heterogeneous_tp")
            except Exception:
                pass
            # ``logical_reducer`` is intentionally NOT advertised on the
            # strength of the module being importable. The full data-path
            # integration — a DDP comm hook that delegates per-bucket gradient
            # reduction to ``LogicalIntervalReducer.reduce_grad`` — is not
            # yet wired in ``ddp_hooks.py``. Without that, the planner
            # would emit ``tp_reduced_shape_repair`` candidates whose
            # post-recovery training silently mis-reduces gradients across
            # heterogeneous DP replicas. We gate the feature on the wiring
            # being real so the planner correctly falls back to
            # ``dp:drop_structural_unit`` or ``restore_checkpoint``.
            if _logical_reducer_wired_into_ddp():
                features.add("logical_reducer")
        return features

    # --- Live recovery dispatchers (delegated from RecoveryPlanExecutor) ---

    def lease_spare(self, *, spare_ranks: list[int] | tuple[int, ...] = (), **extra: Any) -> dict[str, Any]:
        if self.session is not None:
            current = list(self.session._objects.get("leased_spares", []))
            current.extend(int(r) for r in spare_ranks)
            self.session._objects["leased_spares"] = current
        # Route the lease through the substrate control plane so the dormant
        # spare ranks waiting on `commands_after(seq)` wake up. The aggregator
        # promotes "lease_spare" events into per-rank commands using
        # `target_ranks` (see fluidft/runtime/aggregator.py::event).
        target_ranks = list(int(r) for r in (extra.get("target_ranks") or spare_ranks))
        control_plane = None
        if self.session is not None:
            control_plane = getattr(self.session, "control_plane", None) or self.session._objects.get(
                "control_plane"
            )
        if control_plane is not None and getattr(control_plane, "enabled", True):
            try:
                control_plane.event(
                    "lease_spare",
                    spare_ranks=list(int(r) for r in spare_ranks),
                    target_ranks=target_ranks,
                    replica_id=extra.get("replica_id"),
                    replaces_rank=extra.get("replaces_rank"),
                    metadata=dict(extra.get("metadata") or {}),
                )
            except Exception:
                # Best-effort: if the control plane is unreachable we still
                # mark the in-memory leased_spares state above.
                pass
        return {"status": "applied", "leased": list(spare_ranks), "target_ranks": target_ranks}

    def copy_shard_peer(self, **inputs: Any) -> dict[str, Any]:
        try:
            import torch.distributed as dist
        except Exception:
            return {"status": "skipped", "reason": "torch.distributed unavailable"}
        if not (dist.is_available() and dist.is_initialized()):
            return {"status": "skipped", "reason": "process group not initialized"}

        rank = int(os.environ.get("RANK", "0"))
        model = (self.session._objects.get("model") if self.session is not None else None)
        optimizer = (self.session._objects.get("optimizer") if self.session is not None else None)

        mode = inputs.get("mode")
        if mode == "reshard_slices":
            from fluidft.backend.pytorch.heterogeneous_tp import (
                build_reshard_plan_for_region,
                _column_or_row_shard_dim,
            )
            from fluidft.backend.pytorch.peer_transfer import execute_reshard_slice_moves

            damaged_replica_id = str(inputs.get("replica_id", ""))
            old_tp = int(inputs.get("old_tp_degree"))
            new_tp = int(inputs.get("new_tp_degree"))
            failed_idx = list(inputs.get("failed_tp_indices", ()))
            old_ranks = tuple(int(r) for r in inputs.get("old_ranks", ()))
            new_ranks = tuple(int(r) for r in inputs.get("new_ranks", ()))
            peer_ranks = tuple(int(r) for r in inputs.get("peer_ranks", ()))
            include_optim = bool(inputs.get("include_optimizer", True))

            target_model = getattr(model, "module", model)
            if target_model is None:
                return {"status": "skipped", "reason": "no model"}

            all_moves = []
            for fqn, param in target_model.named_parameters():
                shape = tuple(int(v) for v in getattr(param, "shape", ()))
                if not shape:
                    continue
                if hasattr(param, "to_local"):
                    try:
                        loc = param.to_local()
                        shape = tuple(int(v) for v in loc.shape)
                    except Exception:
                        pass
                dim = _column_or_row_shard_dim(fqn)
                # The local shape is already a *shard* — the slice algorithm
                # reasons about the **global** dimension. Recover global from
                # local by multiplying by old TP degree along the shard dim.
                global_shape = list(shape)
                global_shape[dim] = global_shape[dim] * old_tp
                plan = build_reshard_plan_for_region(
                    fqn=fqn,
                    region_id=f"param.{fqn}",
                    shape=tuple(global_shape),
                    shard_dim=dim,
                    old_tp=old_tp,
                    new_tp=new_tp,
                    failed_old_indices=failed_idx,
                    old_ranks=old_ranks,
                    new_ranks=new_ranks,
                    peer_old_ranks=peer_ranks,
                )
                all_moves.extend(plan.moves)
            report = execute_reshard_slice_moves(
                model=model,
                optimizer=optimizer,
                rank=rank,
                moves=all_moves,
                include_optimizer=include_optim,
            )
            return {
                "status": "applied",
                "mode": "reshard_slices",
                "moves": len(all_moves),
                **report.as_dict(),
            }

        # Default: same-shape swap — copy whole local-shard tensors src→dst.
        from fluidft.backend.pytorch.peer_transfer import copy_shard_peer as _copy_shard_peer
        report = _copy_shard_peer(
            model=model,
            optimizer=optimizer,
            src_rank=int(inputs.get("src_rank")),
            dst_rank=int(inputs.get("dst_rank")),
            rank=rank,
            include_optimizer=bool(inputs.get("include_optimizer", True)),
        )
        return {"status": "applied", "mode": "same_shape", **report.as_dict()}

    # --- Pipeline-parallel live recovery delegators -----------------------
    # These are thin wrappers so the executor's handlers (`_migrate_pp_layers`,
    # `_rebuild_pipeline_schedule`, `_update_pipeline_ranks`) take the backend
    # path instead of recording the op. The real work lives in
    # `fluidft.backend.pytorch.pipeline.PipelineRuntime`, which the session
    # auto-binds in `FluidSession.realize()` when a PP realization is attached.

    def _pipeline_runtime(self) -> Any | None:
        if self.session is None:
            return None
        return self.session._objects.get("pipeline_runtime")

    def migrate_pp_layers(self, **inputs: Any) -> dict[str, Any]:
        runtime = self._pipeline_runtime()
        if runtime is None:
            return {"status": "skipped", "reason": "no pipeline_runtime"}
        new_assignment = list(inputs.get("new_assignment") or ())
        if not new_assignment:
            return {"status": "skipped", "reason": "empty new_assignment"}
        group = self.session._objects.get("pipeline_group") if self.session is not None else None
        optimizer_state = inputs.get("optimizer_state")
        stats = runtime.migrate_to(new_assignment, group=group, optimizer_state=optimizer_state)
        report = {
            "moves": getattr(stats, "moves", 0),
            "bytes_sent": getattr(stats, "bytes_sent", 0),
            "bytes_recvd": getattr(stats, "bytes_recvd", 0),
            "new_assignment": new_assignment,
        }
        return {"status": "applied", **report}

    def rebuild_pipeline_schedule(self, **inputs: Any) -> dict[str, Any]:
        runtime = self._pipeline_runtime()
        if runtime is None:
            return {"status": "skipped", "reason": "no pipeline_runtime"}
        example_input = inputs.get("example_input") or (
            self.session._objects.get("pipeline_example_input") if self.session is not None else None
        )
        group = self.session._objects.get("pipeline_group") if self.session is not None else None
        stage = runtime.build_stage(example_input=example_input, group=group)
        if self.session is not None:
            self.session._objects["pipeline_stage"] = stage
        return {
            "status": "applied",
            "stage_index": runtime.stage_index(),
            "num_stages": runtime.num_stages(),
        }

    def update_pipeline_ranks(self, **inputs: Any) -> dict[str, Any]:
        runtime = self._pipeline_runtime()
        if runtime is None:
            return {"status": "skipped", "reason": "no pipeline_runtime"}
        new_ranks = tuple(int(r) for r in (inputs.get("surviving_ranks") or ()))
        runtime.update_pipeline_ranks(new_ranks)
        if self.session is not None:
            self.session._objects["pipeline_ranks"] = list(new_ranks)
        return {"status": "applied", "surviving_ranks": list(new_ranks)}

    def build_per_replica_tp_group(self, **inputs: Any) -> dict[str, Any]:
        try:
            import torch.distributed as dist
        except Exception:
            return {"status": "skipped", "reason": "torch.distributed unavailable"}
        if not (dist.is_available() and dist.is_initialized()):
            if self.session is not None:
                self.session._objects["per_replica_tp_groups"] = list(inputs.get("group_specs", ()))
            return {"status": "skipped", "reason": "process group not initialized"}
        specs = list(inputs.get("group_specs", ()) or ())
        # Sort by creation_order to satisfy the §15 global-ordering invariant.
        specs.sort(key=lambda s: (int(s.get("epoch", 0)), int(s.get("creation_order", 0)), str(s.get("id", ""))))
        rank = int(os.environ.get("RANK", "0"))
        groups: dict[str, Any] = {}
        for spec in specs:
            members = tuple(int(m) for m in spec.get("members", ()))
            if not members:
                continue
            try:
                # Every rank participates in `new_group`; non-members get None back.
                new_group = dist.new_group(ranks=list(members), backend=str(spec.get("backend", "nccl")))
            except Exception as exc:
                return {"status": "failed", "reason": f"new_group failed: {exc}", "id": spec.get("id")}
            replica_id = spec.get("replica_id") or spec.get("id")
            if rank in members:
                groups[str(replica_id)] = new_group
        if self.session is not None:
            existing = self.session._objects.get("replica_tp_groups", {})
            existing.update(groups)
            self.session._objects["replica_tp_groups"] = existing
        return {"status": "applied", "groups": list(groups.keys())}

    def install_logical_reducer(self, *, enabled: bool = True, weights: dict[str, float] | None = None, **_extra: Any) -> dict[str, Any]:
        from fluidft.backend.pytorch.reducer import install_logical_reducer as _install
        rank = int(os.environ.get("RANK", "0"))
        weights_d = {str(k): float(v) for k, v in (weights or {}).items()}
        homogeneous = len(set(weights_d.values())) <= 1
        cross_pg = None
        if self.session is not None:
            cross_pg = self.session._objects.get("cross_replica_group")
        reducer = _install(
            rank=rank,
            weights=weights_d,
            cross_replica_group=cross_pg,
            homogeneous=homogeneous,
        )
        if self.session is not None:
            self.session._objects["logical_reducer"] = reducer
        return {"status": "applied", "homogeneous": homogeneous, "weights": weights_d}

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
            pg = (
                getattr(self.session, "_objects", {}).get("ddp_process_group")
                if self.session is not None
                else None
            ) or dist.group.WORLD
            device_ids = None
            try:
                import torch

                if torch.cuda.is_available():
                    device_ids = [local_rank]
            except Exception:
                device_ids = None
            tp_mesh_present = (
                self.session is not None
                and self.session._objects.get("tp_device_mesh") is not None
            )
            has_dtensor_params = any(
                hasattr(p, "to_local") for p in model.parameters() if hasattr(p, "to_local")
            )
            if tp_mesh_present or has_dtensor_params:
                # Cross-DP gradient sync is handled by either the dp axis of
                # the DTensor mesh (homogeneous TP) or the logical interval
                # reducer installed during recovery (heterogeneous TP). Stock
                # DDP cannot broadcast DTensor parameters.
                ddp_model = model
            else:
                ddp_model = DDP(model, device_ids=device_ids, process_group=pg)

        group_ranks = _process_group_ranks(pg)
        ddp_state = WeightedDDPState(
            process_group=pg,
            rank_to_weight={r: 1.0 for r in (group_ranks or tuple(range(world_size)))},
            local_rank=rank,
            group_ranks=group_ranks,
        )
        if hasattr(ddp_model, "register_comm_hook") and pg is not None:
            install_weighted_hook(ddp_model, ddp_state)

        sampler = None
        loader = dataloader
        if dataloader is None and dataset is not None:
            sampler_rank = rank
            sampler_world_size = world_size
            if self.session is not None:
                sampler_rank = int(self.session._objects.get("sampler_rank", sampler_rank))
                sampler_world_size = int(self.session._objects.get("sampler_world_size", sampler_world_size))
            sampler = FluidDistributedSampler(
                dataset,
                rank=sampler_rank,
                world_size=sampler_world_size,
                global_batch=batch_size or world_size,
            )
            loader = DataLoader(dataset, batch_size=sampler.local_batch_size() or 1, sampler=sampler)

        if self.session is not None:
            self.session._objects["model"] = model
            self.session._objects["optimizer"] = optimizer
            self.session._objects["scheduler"] = scheduler
            self.session._objects["ddp_state"] = ddp_state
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
        named_params = _named_tensors(model, "named_parameters")
        param_names = {id(param): name for name, param in named_params}
        for name, param in named_params:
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
        for param, state in (getattr(optimizer, "state", {}) or {}).items():
            param_name = param_names.get(id(param), f"param_{len(regions)}")
            if not isinstance(state, dict):
                continue
            for state_name, value in state.items():
                if not hasattr(value, "shape") and not hasattr(value, "dtype"):
                    continue
                region_id = f"optimizer.state.{param_name}.{state_name}"
                regions[region_id] = StateRegion(
                    id=region_id,
                    kind=RegionKind.OPTIMIZER,
                    criticality=_preserve_value(self.policy.preserve.get("optimizer", "exact")),
                    fqn=f"{param_name}.{state_name}",
                    shape=tuple(getattr(value, "shape", ())),
                    dtype=str(getattr(value, "dtype", "")) or None,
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
        state = LayoutState(
            devices=devices,
            organization=Organization(meshes={mesh.name: mesh}),
            realizations=realizations,
            regions=regions,
            sources=sources,
            policy=self.policy,
        )
        if "tp" in state.mesh.axis_names:
            try:
                from fluidft.backend.pytorch.dtensor_tp import attach_current_shard_map

                state = attach_current_shard_map(state, axis_name="tp")
            except Exception:
                pass
        return state

    def reshard_dtensor(self, **kwargs: Any) -> dict[str, Any]:
        from fluidft.backend.pytorch.dtensor_tp import execute_live_reshard

        objects = getattr(self.session, "_objects", {}) if self.session is not None else {}
        return execute_live_reshard(objects, **kwargs)

    def validate_shard_map(self, shard_map: Any = None, **kwargs: Any) -> dict[str, Any]:
        from fluidft.backend.pytorch.dtensor_tp import merged_shard_map, validate_shard_map

        if shard_map is None:
            state = getattr(self.session, "state", None) if self.session is not None else None
            if state is None:
                return {"ok": False, "reason": "no session state"}
            shard_map = merged_shard_map(state)
        return validate_shard_map(shard_map, **kwargs)


def _logical_reducer_wired_into_ddp() -> bool:
    """Return True iff the DDP comm hook actually delegates per-bucket
    gradient reduction to ``LogicalIntervalReducer.reduce_grad``.

    This gates the ``logical_reducer`` backend feature: the planner should
    only consider ``tp_reduced_shape_repair`` (which produces a
    heterogeneous-TP DP mesh) when training on that mesh actually computes
    gradients correctly. Today the integration isn't landed — see the
    audit note in ``backend/pytorch/ddp_hooks.py``. Until a hook delegates
    to ``LogicalIntervalReducer``, return False so the planner falls back
    to ``dp:drop_structural_unit`` or ``restore_checkpoint`` instead of
    silently mis-reducing.
    """
    try:
        from fluidft.backend.pytorch import ddp_hooks
    except Exception:
        return False
    return getattr(ddp_hooks, "_HETEROGENEOUS_REDUCER_HOOK_INSTALLED", False)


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


def _process_group_ranks(pg: Any) -> tuple[int, ...]:
    if pg is None:
        return ()
    try:
        import torch.distributed as dist

        if hasattr(dist, "get_process_group_ranks"):
            return tuple(int(v) for v in dist.get_process_group_ranks(pg))
    except Exception:
        return ()
    return ()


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
