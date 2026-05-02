"""Runtime executor for compiled FluidFT recovery plans."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fluidft.ir.ops import OpKind, PlanState, RecoveryPlan, TransitionIROp
from fluidft.runtime.staging import StagingArea


@dataclass
class ExecutedOp:
    id: str
    kind: str
    status: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class RecoveryExecutionRecord:
    plan: RecoveryPlan
    committed: bool
    ops: list[ExecutedOp] = field(default_factory=list)
    source_ops: list[TransitionIROp] = field(default_factory=list)
    compensations: list[ExecutedOp] = field(default_factory=list)


class RecoveryPlanExecutor:
    """Conservative executor for the v0.1 transition IR.

    The executor runs local, safe operations directly and requires backend
    hooks for runtime-specific mutation. Process restart is reported to the
    caller by default instead of killing the current process inside tests or
    notebooks; production launchers can opt in with ``allow_exit=True``.
    """

    def __init__(
        self,
        *,
        session: Any | None = None,
        backend: Any | None = None,
        allow_exit: bool = False,
        strict_handlers: bool = True,
    ) -> None:
        self.session = session
        self.backend = backend
        self.allow_exit = bool(allow_exit)
        # When True (the default), transfer ops (copy_region,
        # copy_shard_from_peer, repartition_region) that lack a backend
        # installer raise instead of silently recording. The thesis's
        # "no silent fallback" contract is what this enforces; planner-only
        # tests, simulators, and any flow that constructs the executor
        # without a real backend installed should pass ``strict_handlers=False``
        # explicitly so the intent is visible at the call site.
        self.strict_handlers = bool(strict_handlers)
        self.records: list[RecoveryExecutionRecord] = []
        self.staging = StagingArea()
        if session is not None and not hasattr(session, "_staging"):
            try:
                session._staging = self.staging
            except (AttributeError, TypeError):
                pass

    def execute(self, plan: RecoveryPlan) -> RecoveryExecutionRecord:
        plan.certificate.require()
        # Pre-ACK validation (design §13): each op is checked against the
        # local runtime before any mutation. A single NACK aborts the plan.
        for op in plan.ops:
            ok, reason = self.validate_op(op)
            if not ok:
                raise ValueError(f"validate_op({_kind_value(op.kind)}) NACK: {reason}")
        record = RecoveryExecutionRecord(plan=plan.transition(PlanState.PREPARED), committed=False)
        try:
            record.plan = record.plan.transition(PlanState.STAGED)
            for op in record.plan.ops:
                executed = self._dispatch(op)
                record.ops.append(executed)
                record.source_ops.append(op)
            record.plan = record.plan.transition(PlanState.COMMITTING)
            record.plan = record.plan.transition(PlanState.COMMITTED)
            record.committed = True
            for op in record.source_ops:
                self.staging.commit(op.id)
        except Exception as exc:
            record.ops.append(
                ExecutedOp(
                    id="execution-error",
                    kind="exception",
                    status="failed",
                    detail={"type": type(exc).__name__, "message": str(exc)},
                )
            )
            self._run_compensating_ops(record)
            if record.plan.state not in {PlanState.COMMITTED, PlanState.ABORTED, PlanState.FAILED}:
                record.plan = record.plan.transition(PlanState.FAILED)
            raise
        finally:
            self.records.append(record)
        return record

    def _run_compensating_ops(self, record: RecoveryExecutionRecord) -> None:
        """Iterate executed ops in reverse and run any populated
        ``compensating_op`` (design §13). Best-effort: failures are recorded
        as ``compensation_failed`` but do not propagate.

        Each op's staged ``session._objects`` mutations are rolled back via
        ``staging.abort(..., store=...)`` BEFORE its compensating_op fires,
        so the inverse op sees the pre-mutation live store."""
        store = (
            self.session._objects
            if self.session is not None and hasattr(self.session, "_objects")
            else None
        )
        for source_op in reversed(record.source_ops):
            self.staging.abort(source_op.id, store=store)
            comp = getattr(source_op, "compensating_op", None)
            if comp is None:
                continue
            try:
                executed = self._dispatch(comp)
                record.compensations.append(executed)
            except Exception as exc:  # pragma: no cover - best-effort
                record.compensations.append(
                    ExecutedOp(
                        id=getattr(comp, "id", "compensation"),
                        kind=_kind_value(getattr(comp, "kind", "unknown")),
                        status="compensation_failed",
                        detail={"error": str(exc)},
                    )
                )

    def validate_op(self, op: TransitionIROp) -> tuple[bool, str | None]:
        """Per-rank pre-ACK validation hook (design §13).

        Returns ``(ok, reason)``. A False return is the caller's signal to
        post NACK to the coordinator and abort the plan before any mutation.
        Default policy applies cheap, local checks; a backend can override
        by exposing ``validate_op(op)`` (returning the same tuple).
        """
        if self.backend is not None and hasattr(self.backend, "validate_op"):
            try:
                result = self.backend.validate_op(op)
            except Exception as exc:  # pragma: no cover - backend contract
                return False, f"backend.validate_op raised: {exc}"
            if result is None:
                return True, None
            return bool(result[0]), result[1] if len(result) > 1 else None
        kind = _kind_value(op.kind)
        # LEASE_DEVICES / ADMIT_UNIT / HOLD_SPARE / MARK_FAILED / MARK_DEGRADED:
        # device list must be non-empty (otherwise the op is structurally a no-op).
        if kind in {
            OpKind.LEASE_DEVICES.value,
            OpKind.ADMIT_UNIT.value,
            OpKind.HOLD_SPARE.value,
            OpKind.MARK_FAILED.value,
            OpKind.MARK_DEGRADED.value,
        }:
            if not _device_id_list(op.inputs):
                return False, f"{kind}: empty device list"
        # REBUILD_GROUP: must specify members, group_specs, or a replace mapping.
        if kind == OpKind.REBUILD_GROUP.value:
            if not (
                op.inputs.get("members")
                or op.inputs.get("group_specs")
                or op.inputs.get("replace")
            ):
                return False, "rebuild_group: no members, group_specs, or replace mapping"
        # LOAD_CHECKPOINT: a checkpoint manager or explicit path must exist.
        if kind == OpKind.LOAD_CHECKPOINT.value:
            has_manager = (
                self.session is not None
                and getattr(self.session, "_checkpoint_manager", None) is not None
            ) or (
                self.backend is not None and hasattr(self.backend, "load_checkpoint")
            )
            has_path = bool(op.inputs.get("path")) and str(op.inputs.get("path")) != "latest_committed_checkpoint"
            if not (has_manager or has_path):
                return False, "load_checkpoint: no manager registered and no committed path"
        # WAIT_CHECKPOINT_COMMIT with required=True: same constraint.
        if kind == OpKind.WAIT_CHECKPOINT_COMMIT.value and op.inputs.get("required", False):
            has_manager = (
                self.session is not None
                and getattr(self.session, "_checkpoint_manager", None) is not None
            ) or (
                self.backend is not None and hasattr(self.backend, "checkpoint_manager")
            )
            if not has_manager:
                return False, "wait_checkpoint_commit: required but no checkpoint manager"
        # MIGRATE_PP_LAYERS / REBUILD_PIPELINE_SCHEDULE / UPDATE_PIPELINE_RANKS:
        # require a PipelineRuntime when no backend takes over. (Backend path
        # is checked above; here we are in the default-handler path.)
        pipeline_op_to_backend_attr = {
            OpKind.MIGRATE_PP_LAYERS.value: "migrate_pp_layers",
            OpKind.REBUILD_PIPELINE_SCHEDULE.value: "rebuild_pipeline_schedule",
            OpKind.UPDATE_PIPELINE_RANKS.value: "update_pipeline_ranks",
        }
        if kind in pipeline_op_to_backend_attr:
            backend_handles = self.backend is not None and hasattr(
                self.backend, pipeline_op_to_backend_attr[kind]
            )
            has_runtime = (
                self.session is not None
                and getattr(self.session, "_objects", {}).get("pipeline_runtime") is not None
            )
            if not (backend_handles or has_runtime):
                return False, f"{kind}: no PipelineRuntime registered and no backend override"
        # RESHARD_DTENSOR: cross-mesh path requires bridge-PG provider when
        # target mesh contains ranks not in source. We accept any of the
        # following signals that the target mesh will be determinable at
        # dispatch time:
        #   - explicit op.inputs["target_mesh"]
        #   - op.inputs has the structural fields (target_shape /
        #     mesh_shape / mesh_dim_names) that RectangularReshapeRealization
        #     emits — the handler will materialize the mesh from these
        #   - session._objects["dtensor_target_mesh"] already populated
        #     by an earlier BUILD_DEVICE_MESH op in the same plan
        if kind == OpKind.RESHARD_DTENSOR.value:
            has_target = (
                bool(op.inputs.get("target_mesh"))
                or bool(op.inputs.get("target_shape"))
                or bool(op.inputs.get("mesh_shape"))
                or (
                    self.session is not None
                    and getattr(self.session, "_objects", {}).get("dtensor_target_mesh") is not None
                )
            )
            if not has_target:
                return False, "reshard_dtensor: target_mesh not set (need BUILD_DEVICE_MESH first)"
        return True, None

    def _dispatch(self, op: TransitionIROp) -> ExecutedOp:
        kind = _kind_value(op.kind)
        if kind == OpKind.INSTALL_DDP_HOOK.value:
            return self._install_ddp_hook(op)
        if kind == OpKind.UPDATE_SAMPLER_WEIGHTS.value:
            return self._update_sampler_weights(op)
        if kind == OpKind.LOAD_CHECKPOINT.value:
            return self._load_checkpoint(op)
        if kind == OpKind.REBUILD_GROUP.value:
            return self._rebuild_group(op)
        if kind == OpKind.BUILD_DEVICE_MESH.value:
            return self._build_device_mesh(op)
        if kind == OpKind.RESHARD_DTENSOR.value:
            return self._reshard_dtensor(op)
        if kind == OpKind.VALIDATE_SHARD_MAP.value:
            return self._validate_shard_map(op)
        if kind == OpKind.EXIT_FOR_RESTART.value:
            return self._exit_for_restart(op)
        if kind == OpKind.COMMIT_EPOCH.value:
            return self._commit_epoch(op)
        if kind == OpKind.LEASE_SPARE.value:
            return self._lease_spare(op)
        if kind == OpKind.COPY_SHARD_FROM_PEER.value:
            return self._copy_shard_from_peer(op)
        if kind == OpKind.BUILD_PER_REPLICA_TP_GROUP.value:
            return self._build_per_replica_tp_group(op)
        if kind == OpKind.REBUILD_LOCAL_MODULES.value:
            return self._rebuild_local_modules(op)
        if kind == OpKind.INSTALL_LOGICAL_REDUCER.value:
            return self._install_logical_reducer(op)
        if kind == OpKind.QUIESCE.value:
            return self._quiesce(op)
        if kind == OpKind.MARK_FAILED.value:
            return self._mark_failed(op)
        if kind == OpKind.MARK_DEGRADED.value:
            return self._mark_degraded(op)
        if kind == OpKind.LEASE_DEVICES.value:
            return self._lease_devices(op)
        if kind == OpKind.ADMIT_UNIT.value:
            return self._admit_unit(op)
        if kind == OpKind.HOLD_SPARE.value:
            return self._hold_spare(op)
        if kind == OpKind.REBIND_REGION.value:
            return self._rebind_region(op)
        if kind == OpKind.COPY_REGION.value:
            return self._copy_region(op)
        if kind == OpKind.REPARTITION_REGION.value:
            return self._repartition_region(op)
        if kind == OpKind.WAIT_CHECKPOINT_COMMIT.value:
            return self._wait_checkpoint_commit(op)
        if kind == OpKind.ABORT_BOUNDARY.value:
            return self._abort_boundary(op)
        if kind == OpKind.RESTORE_BOUNDARY.value:
            return self._restore_boundary(op)
        if kind == OpKind.FAIL_CLOSED.value:
            return self._fail_closed(op)
        if kind == OpKind.MIGRATE_PP_LAYERS.value:
            return self._migrate_pp_layers(op)
        if kind == OpKind.REBUILD_PIPELINE_SCHEDULE.value:
            return self._rebuild_pipeline_schedule(op)
        if kind == OpKind.UPDATE_PIPELINE_RANKS.value:
            return self._update_pipeline_ranks(op)
        return ExecutedOp(op.id, kind, "recorded", {"inputs": dict(op.inputs)})

    def _install_ddp_hook(self, op: TransitionIROp) -> ExecutedOp:
        weights = _rank_weights(op.inputs)
        ddp_state = self._object("ddp_state")
        if ddp_state is not None and hasattr(ddp_state, "set_rank_weights"):
            ddp_state.set_rank_weights(weights, version=op.inputs.get("epoch"))
            return ExecutedOp(op.id, _kind_value(op.kind), "applied", {"rank_weights": weights})
        if self.backend is not None and hasattr(self.backend, "install_ddp_hook"):
            self.backend.install_ddp_hook(weights)
            return ExecutedOp(op.id, _kind_value(op.kind), "delegated", {"rank_weights": weights})
        return ExecutedOp(op.id, _kind_value(op.kind), "recorded", {"rank_weights": weights})

    def _update_sampler_weights(self, op: TransitionIROp) -> ExecutedOp:
        weights = _rank_weights(op.inputs)
        sampler = self._object("sampler")
        if sampler is not None and hasattr(sampler, "set_rank_weights"):
            sampler.set_rank_weights(weights)
            return ExecutedOp(op.id, _kind_value(op.kind), "applied", {"rank_weights": weights})
        if self.backend is not None and hasattr(self.backend, "update_sampler_weights"):
            self.backend.update_sampler_weights(weights)
            return ExecutedOp(op.id, _kind_value(op.kind), "delegated", {"rank_weights": weights})
        return ExecutedOp(op.id, _kind_value(op.kind), "recorded", {"rank_weights": weights})

    def _load_checkpoint(self, op: TransitionIROp) -> ExecutedOp:
        path = op.inputs.get("path")
        checkpoint_id = op.inputs.get("checkpoint_id")
        if self.backend is not None and hasattr(self.backend, "load_checkpoint"):
            self.backend.load_checkpoint(path, checkpoint_id=checkpoint_id)
            return ExecutedOp(op.id, _kind_value(op.kind), "delegated", {"path": path, "checkpoint_id": checkpoint_id})
        if not path or str(path) == "latest_committed_checkpoint":
            raise RuntimeError("load_checkpoint requires a committed checkpoint path when no backend loader is installed")
        from fluidft.backend.pytorch.dcp import DCPCheckpointManager

        model = self._object("model")
        optimizer = self._object("optimizer")
        scheduler = self._object("scheduler")
        checkpoint_path = Path(str(path))
        if (checkpoint_path / "registry.json").exists():
            manager = DCPCheckpointManager(checkpoint_path)
            restored = manager.restore(
                str(checkpoint_id) if checkpoint_id else None,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
            )
            detail = {"path": restored.path, "checkpoint_id": restored.id}
            if self.session is not None and hasattr(self.session, "apply_fluid_state"):
                self.session.apply_fluid_state(manager.last_fluid_state)
        else:
            loaded = DCPCheckpointManager.restore_path(
                checkpoint_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
            )
            detail = {"path": str(checkpoint_path), "checkpoint_id": checkpoint_id}
            if self.session is not None and hasattr(self.session, "apply_fluid_state"):
                self.session.apply_fluid_state(loaded.get("fluid", {}))
        return ExecutedOp(op.id, _kind_value(op.kind), "applied", detail)

    def _rebuild_group(self, op: TransitionIROp) -> ExecutedOp:
        group_specs = tuple(op.inputs.get("group_specs", ()) or ())
        if self.backend is not None and hasattr(self.backend, "rebuild_membership"):
            members = tuple(op.inputs.get("members", ()) or ())
            self.backend.rebuild_membership(members)
            return ExecutedOp(op.id, _kind_value(op.kind), "delegated", {"members": members})
        if group_specs:
            from fluidft.backend.pytorch.process_groups import ProcessGroupManager

            manager = self._object("process_group_manager") or ProcessGroupManager()
            prepared = manager.build_specs(
                epoch=int(op.inputs.get("epoch", 0)),
                groups=list(group_specs),
            )
            if self.session is not None:
                survivors = tuple(self.session._objects.get("survivors", ()) or ())
                failed_ranks = tuple(self.session._objects.get("failed_ranks", ()) or ())
                if survivors:
                    manager.survivors = tuple(int(rank) for rank in survivors)
                if failed_ranks:
                    manager.failed_ranks = tuple(int(rank) for rank in failed_ranks)
                manager.old_process_group = self.session._objects.get("old_process_group")
                self.staging.mutate(op.id, self.session._objects, "process_group_manager", manager)

            # Live activation: when torch.distributed is initialized AND the
            # caller has not explicitly opted into prepared-only mode (e.g.
            # via op.inputs["prepare_only"]=True for unit tests), call
            # ``manager.activate()`` to drive the real ``dist.new_group(...)``.
            # This is the path that turns a planner artefact into a running
            # process group on real GPUs.
            prepare_only = bool(op.inputs.get("prepare_only", False))
            try:
                import torch.distributed as _dist
                live_capable = _dist.is_available() and _dist.is_initialized()
            except ImportError:
                live_capable = False
            if live_capable and not prepare_only:
                manager.allow_live_rebuild = True
                handles = manager.activate(prepared)
                # Stash the new handle by id so the caller can fetch it via
                # session._objects["pg_handles"][spec_id].
                if self.session is not None:
                    existing = dict(self.session._objects.get("pg_handles", {}))
                    existing.update(handles)
                    self.staging.mutate(op.id, self.session._objects, "pg_handles", existing)
                return ExecutedOp(
                    op.id,
                    _kind_value(op.kind),
                    "activated",
                    {"group_specs": [spec.id for spec in prepared],
                     "handle_ids": list(handles.keys())},
                )
            return ExecutedOp(
                op.id,
                _kind_value(op.kind),
                "prepared",
                {"group_specs": [spec.id for spec in prepared]},
            )
        return ExecutedOp(op.id, _kind_value(op.kind), "recorded", {"group_specs": []})

    def _build_device_mesh(self, op: TransitionIROp) -> ExecutedOp:
        if self.backend is not None and hasattr(self.backend, "build_device_mesh"):
            mesh = self.backend.build_device_mesh(**dict(op.inputs))
        else:
            from fluidft.backend.pytorch.dtensor_tp import build_device_mesh

            mesh = build_device_mesh(
                mesh_shape=tuple(op.inputs.get("mesh_shape", ())),
                mesh_dim_names=tuple(op.inputs.get("mesh_dim_names", ())),
                mesh_dim_types=tuple(op.inputs.get("mesh_dim_types", ())) or None,
                device_type=op.inputs.get("device_type"),
            )
        if self.session is not None:
            self.staging.mutate(op.id, self.session._objects, "dtensor_target_mesh", mesh)
        return ExecutedOp(op.id, _kind_value(op.kind), "applied", {"mesh_shape": op.inputs.get("mesh_shape")})

    def _reshard_dtensor(self, op: TransitionIROp) -> ExecutedOp:
        kwargs = dict(op.inputs)
        if "target_mesh" not in kwargs and self.session is not None:
            mesh = self.session._objects.get("dtensor_target_mesh")
            if mesh is not None:
                kwargs["target_mesh"] = mesh
        if self.backend is not None and hasattr(self.backend, "reshard_dtensor"):
            detail = self.backend.reshard_dtensor(**kwargs)
            return ExecutedOp(op.id, _kind_value(op.kind), detail.get("status", "delegated"), detail)
        from fluidft.backend.pytorch.dtensor_tp import execute_live_reshard

        objects = getattr(self.session, "_objects", {}) if self.session is not None else {}
        detail = execute_live_reshard(objects, **kwargs)
        return ExecutedOp(op.id, _kind_value(op.kind), detail.get("status", "applied"), detail)

    def _validate_shard_map(self, op: TransitionIROp) -> ExecutedOp:
        if self.backend is not None and hasattr(self.backend, "validate_shard_map"):
            detail = self.backend.validate_shard_map(**dict(op.inputs))
        else:
            from fluidft.backend.pytorch.dtensor_tp import merged_shard_map, validate_shard_map

            state = getattr(self.session, "state", None) if self.session is not None else None
            if state is None:
                detail = {"ok": False, "reason": "no session state"}
            else:
                detail = validate_shard_map(merged_shard_map(state), **dict(op.inputs))
        status = "applied" if detail.get("ok", False) else "failed"
        if status == "failed":
            raise RuntimeError(f"shard map validation failed: {detail}")
        return ExecutedOp(op.id, _kind_value(op.kind), status, detail)

    def _exit_for_restart(self, op: TransitionIROp) -> ExecutedOp:
        if self.allow_exit:
            raise SystemExit(75)
        return ExecutedOp(op.id, _kind_value(op.kind), "restart_required", {"inputs": dict(op.inputs)})

    def _lease_spare(self, op: TransitionIROp) -> ExecutedOp:
        spares = list(op.inputs.get("spare_ranks", ()) or ())
        if self.backend is not None and hasattr(self.backend, "lease_spare"):
            # Flow `target_ranks` so the substrate aggregator only wakes the
            # addressed spares (Item 2 of the unify-spare-lifecycle plan).
            # `target_ranks` defaults to the same list of spare ranks, but
            # callers may override (e.g. tests that exercise filtering).
            extra_kwargs = {k: v for k, v in op.inputs.items() if k != "spare_ranks"}
            extra_kwargs.setdefault(
                "target_ranks",
                list(int(r) for r in spares),
            )
            detail = self.backend.lease_spare(spare_ranks=spares, **extra_kwargs)
            return ExecutedOp(op.id, _kind_value(op.kind), detail.get("status", "applied"), detail)
        if self.session is not None:
            current = list(self.session._objects.get("leased_spares", []))
            current.extend(int(r) for r in spares)
            self.staging.mutate(op.id, self.session._objects, "leased_spares", current)
            for r in spares:
                device = self.session.state.devices.get(str(r)) if getattr(self.session, "state", None) else None
                if device is not None:
                    from fluidft.core.state import DeviceState
                    from dataclasses import replace as _replace
                    self.session.state = _replace(
                        self.session.state,
                        devices={**self.session.state.devices, str(r): _replace(device, state=DeviceState.ACTIVE)},
                    )
        return ExecutedOp(op.id, _kind_value(op.kind), "applied", {"leased": spares})

    def _copy_shard_from_peer(self, op: TransitionIROp) -> ExecutedOp:
        if self.backend is not None and hasattr(self.backend, "copy_shard_peer"):
            detail = self.backend.copy_shard_peer(**dict(op.inputs))
            return ExecutedOp(op.id, _kind_value(op.kind), detail.get("status", "applied"), detail)
        if self.strict_handlers:
            raise RuntimeError(
                f"copy_shard_from_peer requires a backend installer (strict_handlers=True); "
                f"realization emitted a real shard transfer that cannot be silently skipped"
            )
        return ExecutedOp(
            op.id,
            _kind_value(op.kind),
            "recorded",
            {
                "reason": "no backend.copy_shard_peer; shard transfer skipped (set strict_handlers=True to fail loud)",
                "inputs": dict(op.inputs),
            },
        )

    def _build_per_replica_tp_group(self, op: TransitionIROp) -> ExecutedOp:
        if self.backend is not None and hasattr(self.backend, "build_per_replica_tp_group"):
            detail = self.backend.build_per_replica_tp_group(**dict(op.inputs))
            return ExecutedOp(op.id, _kind_value(op.kind), detail.get("status", "applied"), detail)
        if self.session is not None:
            specs = list(op.inputs.get("group_specs", ()) or ())
            self.staging.mutate(op.id, self.session._objects, "per_replica_tp_groups", specs)
        return ExecutedOp(op.id, _kind_value(op.kind), "recorded", {"inputs": dict(op.inputs)})

    def _rebuild_local_modules(self, op: TransitionIROp) -> ExecutedOp:
        callback = None
        if self.session is not None:
            callback = getattr(self.session, "_rebuild_callback", None)
        if callback is not None:
            try:
                detail = callback(dict(op.inputs)) or {"status": "applied"}
            except Exception as exc:
                return ExecutedOp(op.id, _kind_value(op.kind), "failed", {"error": str(exc)})
            return ExecutedOp(op.id, _kind_value(op.kind), detail.get("status", "applied"), detail)
        if self.backend is not None and hasattr(self.backend, "rebuild_local_modules"):
            detail = self.backend.rebuild_local_modules(**dict(op.inputs))
            return ExecutedOp(op.id, _kind_value(op.kind), detail.get("status", "applied"), detail)
        return ExecutedOp(op.id, _kind_value(op.kind), "recorded", {"inputs": dict(op.inputs)})

    def _install_logical_reducer(self, op: TransitionIROp) -> ExecutedOp:
        if self.backend is not None and hasattr(self.backend, "install_logical_reducer"):
            detail = self.backend.install_logical_reducer(**dict(op.inputs))
            return ExecutedOp(op.id, _kind_value(op.kind), detail.get("status", "applied"), detail)
        if self.session is not None:
            self.staging.mutate(
                op.id, self.session._objects, "logical_reducer_config", dict(op.inputs)
            )
        return ExecutedOp(op.id, _kind_value(op.kind), "recorded", {"inputs": dict(op.inputs)})

    def _quiesce(self, op: TransitionIROp) -> ExecutedOp:
        """Synchronize live ranks via dist.barrier when safe; otherwise record.

        Uses an explicit group from the op inputs (``group``, ``survivors``) to
        avoid barriering on a default group that still references failed ranks.
        """
        if self.backend is not None and hasattr(self.backend, "quiesce"):
            detail = self.backend.quiesce(**dict(op.inputs))
            return ExecutedOp(op.id, _kind_value(op.kind), detail.get("status", "applied"), detail)
        try:
            import torch.distributed as dist
        except ImportError:
            return ExecutedOp(op.id, _kind_value(op.kind), "skipped", {"reason": "torch.distributed unavailable"})
        if not dist.is_available() or not dist.is_initialized():
            return ExecutedOp(op.id, _kind_value(op.kind), "skipped", {"reason": "process group not initialized"})
        group = op.inputs.get("group")
        survivors = op.inputs.get("survivors")
        if group is None and survivors:
            return ExecutedOp(
                op.id,
                _kind_value(op.kind),
                "recorded",
                {"reason": "survivors specified without backend group", "survivors": list(survivors)},
            )
        try:
            dist.barrier(group=group)
            return ExecutedOp(op.id, _kind_value(op.kind), "applied", {"group": str(group) if group else "default"})
        except Exception as exc:
            return ExecutedOp(op.id, _kind_value(op.kind), "failed", {"error": str(exc)})

    def _set_device_states(
        self,
        device_ids,
        new_state,
        *,
        degraded_info=None,
    ) -> list[str]:
        if self.session is None or getattr(self.session, "state", None) is None:
            return []
        from dataclasses import replace
        from fluidft.core.state import DeviceState

        state_enum = (
            new_state if isinstance(new_state, DeviceState)
            else DeviceState(str(new_state).lower())
        )
        new_devices = dict(self.session.state.devices)
        updated: list[str] = []
        for did in device_ids:
            device = new_devices.get(str(did))
            if device is None:
                continue
            kwargs = {"state": state_enum}
            if state_enum is DeviceState.DEGRADED and degraded_info is not None:
                kwargs["degraded"] = degraded_info
            elif state_enum is not DeviceState.DEGRADED:
                kwargs["degraded"] = None
            new_devices[str(did)] = replace(device, **kwargs)
            updated.append(str(did))
        if updated:
            self.session.state = replace(self.session.state, devices=new_devices)
        return updated

    def _mark_failed(self, op: TransitionIROp) -> ExecutedOp:
        device_ids = _device_id_list(op.inputs)
        updated = self._set_device_states(device_ids, "failed")
        return ExecutedOp(op.id, _kind_value(op.kind), "applied", {"failed": updated})

    def _mark_degraded(self, op: TransitionIROp) -> ExecutedOp:
        from fluidft.core.state import Degraded

        device_ids = _device_id_list(op.inputs)
        alpha = float(op.inputs.get("alpha", 0.5))
        reason = str(op.inputs.get("reason", "marked"))
        info = Degraded(alpha=alpha, reason=reason)
        updated = self._set_device_states(device_ids, "degraded", degraded_info=info)
        return ExecutedOp(op.id, _kind_value(op.kind), "applied", {"degraded": updated, "alpha": alpha})

    def _lease_devices(self, op: TransitionIROp) -> ExecutedOp:
        device_ids = _device_id_list(op.inputs)
        if self.backend is not None and hasattr(self.backend, "lease_devices"):
            detail = self.backend.lease_devices(device_ids=device_ids, **{k: v for k, v in op.inputs.items() if k not in {"device_ids", "device_id"}})
            return ExecutedOp(op.id, _kind_value(op.kind), detail.get("status", "applied"), detail)
        if self.session is not None:
            current = list(self.session._objects.get("leased_devices", []))
            current.extend(str(d) for d in device_ids)
            self.staging.mutate(op.id, self.session._objects, "leased_devices", current)
            self._set_device_states(device_ids, "active")
        return ExecutedOp(op.id, _kind_value(op.kind), "applied", {"leased": list(device_ids)})

    def _admit_unit(self, op: TransitionIROp) -> ExecutedOp:
        device_ids = _device_id_list(op.inputs)
        updated = self._set_device_states(device_ids, "active")
        if self.session is not None:
            admitted = list(self.session._objects.get("admitted_units", []))
            admitted.append({"device_ids": list(device_ids), "epoch": op.inputs.get("epoch")})
            self.staging.mutate(op.id, self.session._objects, "admitted_units", admitted)
        return ExecutedOp(op.id, _kind_value(op.kind), "applied", {"admitted": updated})

    def _hold_spare(self, op: TransitionIROp) -> ExecutedOp:
        device_ids = _device_id_list(op.inputs)
        updated = self._set_device_states(device_ids, "spare")
        if self.session is not None:
            held = list(self.session._objects.get("held_spares", []))
            held.extend(str(d) for d in device_ids)
            self.staging.mutate(op.id, self.session._objects, "held_spares", held)
        return ExecutedOp(op.id, _kind_value(op.kind), "applied", {"held": updated})

    def _rebind_region(self, op: TransitionIROp) -> ExecutedOp:
        if self.backend is not None and hasattr(self.backend, "rebind_region"):
            detail = self.backend.rebind_region(**dict(op.inputs))
            return ExecutedOp(op.id, _kind_value(op.kind), detail.get("status", "applied"), detail)
        if self.session is None or getattr(self.session, "state", None) is None:
            return ExecutedOp(op.id, _kind_value(op.kind), "recorded", {"inputs": dict(op.inputs)})
        from dataclasses import replace

        state = self.session.state
        remove_owners = {str(o) for o in (op.inputs.get("remove_owners") or ())}
        replace_ranks = {
            int(k): int(v) for k, v in dict(op.inputs.get("replace_ranks") or {}).items()
        }
        owners = dict(state.ownership.owners)
        changed_regions: list[str] = []
        for region_id, owner_set in owners.items():
            new_set = set()
            mutated = False
            for ref in owner_set:
                ref_rank = getattr(ref, "rank", None)
                ref_dev = getattr(ref, "device_id", None)
                if ref_dev is not None and str(ref_dev) in remove_owners:
                    mutated = True
                    continue
                if ref_rank is not None and ref_rank in replace_ranks:
                    from dataclasses import replace as _r
                    new_set.add(_r(ref, rank=replace_ranks[ref_rank]))
                    mutated = True
                else:
                    new_set.add(ref)
            if mutated:
                owners[region_id] = new_set
                changed_regions.append(region_id)
        from fluidft.core.state import OwnershipTable

        self.session.state = replace(state, ownership=OwnershipTable(owners=owners))
        return ExecutedOp(
            op.id,
            _kind_value(op.kind),
            "applied",
            {
                "regions_changed": changed_regions,
                "removed_owners": sorted(remove_owners),
                "replace_ranks": replace_ranks,
            },
        )

    def _copy_region(self, op: TransitionIROp) -> ExecutedOp:
        if self.backend is not None and hasattr(self.backend, "copy_region"):
            detail = self.backend.copy_region(**dict(op.inputs))
            return ExecutedOp(op.id, _kind_value(op.kind), detail.get("status", "applied"), detail)
        if self.strict_handlers:
            raise RuntimeError(
                "copy_region requires a backend installer (strict_handlers=True); "
                "structural recovery cannot proceed without explicit transfer"
            )
        return ExecutedOp(
            op.id,
            _kind_value(op.kind),
            "recorded",
            {"reason": "no backend.copy_region; transfer skipped (set strict_handlers=True to fail loud)", "inputs": dict(op.inputs)},
        )

    def _repartition_region(self, op: TransitionIROp) -> ExecutedOp:
        if self.backend is not None and hasattr(self.backend, "repartition_region"):
            detail = self.backend.repartition_region(**dict(op.inputs))
            return ExecutedOp(op.id, _kind_value(op.kind), detail.get("status", "applied"), detail)
        if self.strict_handlers:
            raise RuntimeError(
                "repartition_region requires a backend installer (strict_handlers=True)"
            )
        return ExecutedOp(
            op.id,
            _kind_value(op.kind),
            "recorded",
            {"reason": "no backend.repartition_region; skipped (set strict_handlers=True to fail loud)", "inputs": dict(op.inputs)},
        )

    def _wait_checkpoint_commit(self, op: TransitionIROp) -> ExecutedOp:
        import time

        timeout_s = float(op.inputs.get("timeout_s", 60.0))
        poll_s = float(op.inputs.get("poll_s", 0.5))
        manager = None
        if self.session is not None:
            manager = getattr(self.session, "_checkpoint_manager", None)
        if manager is None and self.backend is not None and hasattr(self.backend, "checkpoint_manager"):
            manager = self.backend.checkpoint_manager
        if manager is None:
            if op.inputs.get("required", False):
                raise RuntimeError("wait_checkpoint_commit required but no checkpoint manager registered")
            return ExecutedOp(op.id, _kind_value(op.kind), "skipped", {"reason": "no checkpoint manager"})
        deadline = time.monotonic() + timeout_s
        latest = None
        while time.monotonic() < deadline:
            latest = manager.latest_committed() if hasattr(manager, "latest_committed") else None
            if latest is not None:
                break
            time.sleep(poll_s)
        if latest is None:
            if op.inputs.get("required", False):
                raise RuntimeError(f"wait_checkpoint_commit timed out after {timeout_s}s")
            return ExecutedOp(op.id, _kind_value(op.kind), "timeout", {"timeout_s": timeout_s})
        return ExecutedOp(
            op.id,
            _kind_value(op.kind),
            "applied",
            {
                "checkpoint_id": getattr(latest, "id", str(latest)),
                "step": getattr(latest, "step", None),
            },
        )

    def _abort_boundary(self, op: TransitionIROp) -> ExecutedOp:
        if self.session is None:
            return ExecutedOp(op.id, _kind_value(op.kind), "skipped", {"reason": "no session"})
        boundaries = getattr(self.session, "_boundaries", None)
        if not boundaries:
            return ExecutedOp(op.id, _kind_value(op.kind), "skipped", {"reason": "no active boundary"})
        snapshot = boundaries.pop()
        return ExecutedOp(
            op.id,
            _kind_value(op.kind),
            "applied",
            {"aborted_boundary": getattr(snapshot, "id", str(snapshot))},
        )

    def _restore_boundary(self, op: TransitionIROp) -> ExecutedOp:
        if self.session is None:
            return ExecutedOp(op.id, _kind_value(op.kind), "skipped", {"reason": "no session"})
        target_id = op.inputs.get("snapshot_id") or op.inputs.get("boundary_id")
        boundaries = getattr(self.session, "_boundaries", None) or []
        if target_id is None:
            current = boundaries[-1] if boundaries else None
        else:
            current = next((b for b in boundaries if getattr(b, "id", None) == target_id), None)
        if current is None:
            return ExecutedOp(op.id, _kind_value(op.kind), "skipped", {"reason": "no matching boundary"})
        if hasattr(self.session, "apply_fluid_state"):
            self.session.apply_fluid_state({
                "epoch": getattr(current, "epoch", self.session.epoch),
                "global_step": getattr(current, "global_step", self.session.global_step),
            })
        return ExecutedOp(
            op.id,
            _kind_value(op.kind),
            "applied",
            {"boundary": getattr(current, "id", str(current))},
        )

    def _fail_closed(self, op: TransitionIROp) -> ExecutedOp:
        reason = str(op.inputs.get("reason", "fail_closed"))
        raise RuntimeError(f"fail_closed: {reason}")

    def _migrate_pp_layers(self, op: TransitionIROp) -> ExecutedOp:
        """Run a pipeline-parallel layer migration via PipelineRuntime."""
        if self.backend is not None and hasattr(self.backend, "migrate_pp_layers"):
            detail = self.backend.migrate_pp_layers(**dict(op.inputs))
            return ExecutedOp(op.id, _kind_value(op.kind), detail.get("status", "applied"), detail)
        runtime = self._object("pipeline_runtime")
        if runtime is None:
            return ExecutedOp(
                op.id,
                _kind_value(op.kind),
                "recorded",
                {"reason": "no PipelineRuntime in session._objects['pipeline_runtime']", "inputs": dict(op.inputs)},
            )
        new_assignment = list(op.inputs.get("new_assignment") or ())
        if not new_assignment:
            return ExecutedOp(op.id, _kind_value(op.kind), "skipped", {"reason": "empty new_assignment"})
        group = self._object("pipeline_group")
        optimizer_state = op.inputs.get("optimizer_state")
        try:
            stats = runtime.migrate_to(new_assignment, group=group, optimizer_state=optimizer_state)
        except Exception as exc:  # pragma: no cover - depends on torch.distributed
            return ExecutedOp(op.id, _kind_value(op.kind), "failed", {"error": str(exc)})
        detail = {
            "moves": getattr(stats, "moves", 0),
            "bytes_sent": getattr(stats, "bytes_sent", 0),
            "bytes_recvd": getattr(stats, "bytes_recvd", 0),
            "new_assignment": new_assignment,
        }
        if self.session is not None:
            md = dict(getattr(self.session.state, "metadata", {}) or {})
            assignments = dict(md.get("layer_assignments", {}))
            assignments["pp"] = new_assignment
            md["layer_assignments"] = assignments
            from dataclasses import replace as _r
            self.session.state = _r(self.session.state, metadata=md)
        return ExecutedOp(op.id, _kind_value(op.kind), "applied", detail)

    def _rebuild_pipeline_schedule(self, op: TransitionIROp) -> ExecutedOp:
        """Reconstruct a fresh PipelineStage from the current PipelineRuntime."""
        if self.backend is not None and hasattr(self.backend, "rebuild_pipeline_schedule"):
            detail = self.backend.rebuild_pipeline_schedule(**dict(op.inputs))
            return ExecutedOp(op.id, _kind_value(op.kind), detail.get("status", "applied"), detail)
        runtime = self._object("pipeline_runtime")
        if runtime is None:
            return ExecutedOp(
                op.id,
                _kind_value(op.kind),
                "recorded",
                {"reason": "no PipelineRuntime in session._objects['pipeline_runtime']"},
            )
        example_input = op.inputs.get("example_input") or self._object("pipeline_example_input")
        if example_input is None:
            return ExecutedOp(op.id, _kind_value(op.kind), "skipped", {"reason": "no example_input"})
        group = self._object("pipeline_group")
        try:
            stage = runtime.build_stage(example_input=example_input, group=group)
        except Exception as exc:  # pragma: no cover - depends on torch.distributed
            return ExecutedOp(op.id, _kind_value(op.kind), "failed", {"error": str(exc)})
        if self.session is not None:
            self.staging.mutate(op.id, self.session._objects, "pipeline_stage", stage)
        return ExecutedOp(
            op.id,
            _kind_value(op.kind),
            "applied",
            {"stage_index": runtime.stage_index(), "num_stages": runtime.num_stages()},
        )

    def _update_pipeline_ranks(self, op: TransitionIROp) -> ExecutedOp:
        """Update the surviving rank set on PipelineRuntime + session metadata."""
        new_ranks = list(op.inputs.get("surviving_ranks") or ())
        if self.backend is not None and hasattr(self.backend, "update_pipeline_ranks"):
            detail = self.backend.update_pipeline_ranks(surviving_ranks=new_ranks)
            return ExecutedOp(op.id, _kind_value(op.kind), detail.get("status", "applied"), detail)
        runtime = self._object("pipeline_runtime")
        if runtime is not None and hasattr(runtime, "update_pipeline_ranks"):
            try:
                runtime.update_pipeline_ranks(new_ranks)
            except Exception as exc:
                return ExecutedOp(op.id, _kind_value(op.kind), "failed", {"error": str(exc)})
        if self.session is not None:
            self.staging.mutate(op.id, self.session._objects, "pipeline_ranks", new_ranks)
        return ExecutedOp(op.id, _kind_value(op.kind), "applied", {"surviving_ranks": new_ranks})

    def _commit_epoch(self, op: TransitionIROp) -> ExecutedOp:
        epoch = int(op.inputs.get("epoch", 0))
        if self.session is not None:
            self.session.epoch = epoch
            if getattr(self.session, "state", None) is not None:
                from dataclasses import replace

                self.session.state = replace(self.session.state, epoch=epoch)
        return ExecutedOp(op.id, _kind_value(op.kind), "applied", {"epoch": epoch})

    def _object(self, name: str) -> Any:
        if self.session is not None:
            return getattr(self.session, "_objects", {}).get(name)
        return None


def _kind_value(kind: OpKind | str) -> str:
    return kind.value if isinstance(kind, OpKind) else str(kind)


def _rank_weights(inputs: dict[str, Any]) -> dict[int, float]:
    return {int(k): float(v) for k, v in dict(inputs.get("rank_weights", {}) or {}).items()}


def _device_id_list(inputs: dict[str, Any]) -> list[str]:
    """Coalesce common ways realizations spell device-id sets in op inputs."""
    for key in ("device_ids", "devices", "subjects", "members"):
        value = inputs.get(key)
        if value:
            return [str(v) for v in value]
    single = inputs.get("device_id")
    if single is not None:
        return [str(single)]
    return []


__all__ = ["ExecutedOp", "RecoveryExecutionRecord", "RecoveryPlanExecutor"]
