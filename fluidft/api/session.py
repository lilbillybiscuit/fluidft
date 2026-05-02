"""User-facing FluidFT session API."""

from __future__ import annotations

import os
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable
from urllib import request

from fluidft.api.boundary import Boundary, BoundarySnapshot
from fluidft.api.policy import RecoveryPolicy
from fluidft.control.local_agent import LocalAgentControlPlane
from fluidft.core.state import LayoutState, MeshSpec, RealizationSpec, ResourceEvent, simple_dp_state
from fluidft.planner.solver import RecoveryDecision, RecoverySolver
from fluidft.runtime.control_store import (
    build_etcd_members,
    control_store_mode,
    find_etcd_binary,
    rank_hosts,
    select_etcd_member_ranks,
    start_etcd_member,
)


class RecoveryRequested(RuntimeError):
    """Raised at a recoverable boundary when the control plane reports failure."""

    def __init__(self, step: int, event: ResourceEvent) -> None:
        self.step = int(step)
        self.event = event
        super().__init__(f"recovery requested at step {self.step}: {event.id}")


@dataclass
class FluidSession:
    policy: RecoveryPolicy = field(default_factory=RecoveryPolicy)
    backend: str | Any = "pytorch"
    job_name: str = "fluid-job"
    state: LayoutState | None = None
    solver: RecoverySolver | None = None
    epoch: int = 0
    global_step: int = 0
    control: str | None = None
    bootstrap_addr: str | None = None
    agent_socket: str | None = None
    control_store: str | None = None

    def __post_init__(self) -> None:
        if self.solver is None:
            self.solver = RecoverySolver(policy=self.policy)
        self._objects: dict[str, Any] = {}
        self._boundaries: list[BoundarySnapshot] = []
        self._checkpoint_manager = None
        self._last_execution = None
        self._rebuild_callback = None
        self._control_plane = None
        self._registered_state: dict[str, Any] = {}
        self._last_committed_step = -1
        self._recovery_attempts = 0
        self._control_agent_proc: subprocess.Popen | None = None
        self._control_aggregator_proc: subprocess.Popen | None = None
        self._control_etcd_proc: subprocess.Popen | None = None
        self._control_log_handles: list[Any] = []
        self._abort_monitor = None

    def rebuild_local_modules(self, callback) -> None:
        """Register a callback invoked when REBUILD_LOCAL_MODULES fires.

        The callback receives the op inputs (replica_id, old_tp_degree,
        new_tp_degree, ranks, failed_tp_indices, peer_ranks) and is expected
        to mutate `sess._objects['model']` and `sess._objects['optimizer']`
        in place, then return a status dict.
        """
        self._rebuild_callback = callback

    def is_spare(self) -> bool:
        from fluidft.backend.pytorch.spare import is_spare_rank

        spare_ranks = self._objects.get("spare_ranks")
        return bool(is_spare_rank(spare_ranks))

    def __enter__(self) -> "FluidSession":
        self._maybe_start_control_agent()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop_abort_monitor()
        self._stop_control_agent()
        self._stop_control_aggregator()
        self._stop_control_etcd()
        self._close_control_logs()
        return None

    @property
    def control_plane(self):
        return self._control_plane

    def _maybe_start_control_agent(self) -> None:
        mode = (self.control or os.environ.get("FLUIDFT_CONTROL") or "").lower()
        if mode not in {"auto", "agent"}:
            return
        rank, world_size, local_rank = _rank_env()
        control_port = _int_env("FLUIDFT_CONTROL_PORT", 8766)
        bootstrap = self.bootstrap_addr or os.environ.get("FLUIDFT_BOOTSTRAP_ADDR") or ""
        if mode == "auto" and not bootstrap:
            if rank == 0:
                bootstrap = self._start_rank0_control_stack(world_size, control_port)
            else:
                self._maybe_start_auto_etcd(world_size)
                master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
                bootstrap = f"http://{master_addr}:{control_port}"
        socket_path = self.agent_socket or os.environ.get("FLUIDFT_AGENT_SOCK")
        if not socket_path:
            socket_dir = _run_dir(self.job_name)
            socket_path = str(socket_dir / f"rank-{rank}.sock")
        log_path = _run_dir(self.job_name) / f"rank-{rank}.agent.log"
        log_handle = _open_log(log_path)
        self._control_log_handles.append(log_handle)
        command = [
            sys.executable,
            "-m",
            "fluidft.runtime.agent",
            "--rank",
            str(rank),
            "--world-size",
            str(world_size),
            "--run-id",
            self.job_name,
            "--socket",
            socket_path,
            "--parent-pid",
            str(os.getpid()),
        ]
        if bootstrap:
            command.extend(["--bootstrap", bootstrap])
        self._control_agent_proc = subprocess.Popen(
            command,
            stdout=log_handle,
            stderr=log_handle,
            start_new_session=True,
        )
        client = LocalAgentControlPlane(
            socket_path,
            run_id=self.job_name,
            rank=rank,
        )
        deadline = time.time() + 5.0
        while time.time() < deadline:
            try:
                health = client.healthz()
                if health and health.get("ok"):
                    break
            except Exception:
                time.sleep(0.05)
        else:
            self._stop_control_agent()
            raise RuntimeError("fluidft-agent did not become healthy")
        client.register_rank(
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            job_id=self.job_name,
            pid=os.getpid(),
            parent_pid=os.getpid(),
        )
        self._control_plane = client
        self._objects["control_plane"] = client
        self._objects["world_size"] = world_size
        self._install_abort_monitor(client)

    def _install_abort_monitor(self, control_plane: Any) -> None:
        """Daemon thread that aborts the world PG on rank-failed events.

        NCCL releases the GIL during collectives, so a watchdog that calls
        ``force_shutdown_process_group`` on any control-plane ``rank_failed``
        event unblocks survivors stuck on a hung allgather without the
        trainer needing to poll.
        """

        from fluidft.runtime.rendezvous import install_abort_on_rank_failed

        try:
            self._abort_monitor = install_abort_on_rank_failed(control_plane)
        except Exception as exc:
            import logging

            logging.getLogger(__name__).warning(
                "AbortMonitor install failed: %r", exc
            )
            self._abort_monitor = None

    def _stop_abort_monitor(self) -> None:
        monitor = self._abort_monitor
        self._abort_monitor = None
        if monitor is not None:
            try:
                monitor.shutdown()
            except Exception:
                pass

    def _stop_control_agent(self) -> None:
        proc = self._control_agent_proc
        self._control_agent_proc = None
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)

    def _start_rank0_control_stack(self, world_size: int, control_port: int) -> str:
        etcd_endpoints = self._maybe_start_auto_etcd(world_size)
        host = os.environ.get(
            "FLUIDFT_CONTROL_HOST",
            "127.0.0.1" if world_size == 1 else "0.0.0.0",
        )
        advertised_host = os.environ.get("MASTER_ADDR") or "127.0.0.1"
        bootstrap = f"http://{advertised_host}:{control_port}"
        log_handle = _open_log(_run_dir(self.job_name) / "aggregator.log")
        self._control_log_handles.append(log_handle)
        command = [
            sys.executable,
            "-m",
            "fluidft.runtime.aggregator",
            "--host",
            host,
            "--port",
            str(control_port),
            "--parent-url",
            bootstrap,
        ]
        if etcd_endpoints:
            command.extend(["--etcd", ",".join(etcd_endpoints)])
        self._control_aggregator_proc = subprocess.Popen(
            command,
            stdout=log_handle,
            stderr=log_handle,
            start_new_session=True,
        )
        _wait_http_health(bootstrap, timeout_s=5.0)
        return bootstrap

    def _maybe_start_auto_etcd(self, world_size: int) -> list[str]:
        mode = control_store_mode(world_size, self.control_store)
        if mode == "memory":
            return []
        if mode == "external-etcd":
            endpoints = os.environ.get("FLUIDFT_ETCD_ENDPOINTS") or os.environ.get("FLUIDFT_ETCD_ENDPOINT")
            if not endpoints:
                raise RuntimeError("external-etcd requires FLUIDFT_ETCD_ENDPOINTS")
            return [item.strip() for item in endpoints.split(",") if item.strip()]
        replicas = _int_env("FLUIDFT_ETCD_REPLICAS", 1 if world_size == 1 else min(3, world_size))
        host_map = rank_hosts(world_size, os.environ.get("FLUIDFT_HOSTFILE"))
        selected = select_etcd_member_ranks(
            run_id=self.job_name,
            world_size=world_size,
            replicas=replicas,
            rank_to_host=host_map,
        )
        members = build_etcd_members(
            selected_ranks=selected,
            rank_to_host=host_map,
            client_port=_int_env("FLUIDFT_ETCD_CLIENT_PORT", 2379),
            peer_port=_int_env("FLUIDFT_ETCD_PEER_PORT", 2380),
        )
        endpoints = [member.client_url for member in members]
        etcd_bin = find_etcd_binary(os.environ.get("FLUIDFT_ETCD_BIN"))
        if etcd_bin is None:
            if world_size == 1:
                print(
                    "FluidFT control_store=auto-etcd requested but etcd was not found; "
                    "falling back to MemoryControlLog for this local run.",
                    file=sys.stderr,
                )
                return []
            raise RuntimeError("control_store=auto-etcd requires an etcd binary for multi-node runs")
        rank, _world_size, _local_rank = _rank_env()
        selected_member = next((member for member in members if member.rank == rank), None)
        if selected_member is not None:
            log_handle = _open_log(_run_dir(self.job_name) / f"rank-{rank}.etcd.log")
            self._control_log_handles.append(log_handle)
            data_dir = os.environ.get("FLUIDFT_ETCD_DATA_DIR") or (
                _run_dir(self.job_name) / "etcd" / f"rank-{rank}"
            )
            self._control_etcd_proc = start_etcd_member(
                etcd_bin=etcd_bin,
                member=selected_member,
                members=members,
                run_id=self.job_name,
                data_dir=data_dir,
                stdout=log_handle,
                stderr=log_handle,
            )
        if rank == 0:
            _wait_etcd_health(endpoints, timeout_s=10.0)
        return endpoints

    def _stop_control_aggregator(self) -> None:
        proc = self._control_aggregator_proc
        self._control_aggregator_proc = None
        _terminate_process(proc)

    def _stop_control_etcd(self) -> None:
        proc = self._control_etcd_proc
        self._control_etcd_proc = None
        _terminate_process(proc)

    def _close_control_logs(self) -> None:
        handles = self._control_log_handles
        self._control_log_handles = []
        for handle in handles:
            try:
                handle.close()
            except Exception:
                pass

    def register_mesh(self, mesh: Any) -> Any:
        self._objects["mesh"] = mesh
        if self.state is not None and isinstance(mesh, MeshSpec):
            from dataclasses import replace
            from fluidft.core.state import Organization

            self.state = replace(self.state, organization=Organization(meshes={mesh.name: mesh}))
        return mesh

    def realize(self, realization: Any) -> Any:
        self._objects.setdefault("realizations", []).append(realization)
        if self.state is not None:
            from dataclasses import replace

            self.state = replace(
                self.state,
                realizations=(*self.state.realizations, _realization_spec(realization)),
            )
        # If this is a pipeline-parallel realization with a backing layer
        # factory, eagerly construct a `PipelineRuntime` so the executor's
        # MIGRATE_PP_LAYERS / REBUILD_PIPELINE_SCHEDULE / UPDATE_PIPELINE_RANKS
        # path takes the backend route instead of recording the op.
        # Planner-only realizations (no `layer_factory` / no `num_layers`)
        # are silently skipped so that path keeps working.
        if str(getattr(realization, "kind", "")) == "pipeline_parallel":
            self._maybe_attach_pipeline_runtime(realization)
        return realization

    def _maybe_attach_pipeline_runtime(self, realization: Any) -> None:
        if self._objects.get("pipeline_runtime") is not None:
            return
        params = dict(getattr(realization, "params", {}) or {})
        layer_factory = params.get("layer_factory")
        if layer_factory is None or not callable(layer_factory):
            return
        num_layers = getattr(realization, "num_layers", None)
        if num_layers is None:
            num_layers = params.get("num_layers")
        if num_layers is None:
            return
        try:
            num_layers = int(num_layers)
        except (TypeError, ValueError):
            return
        axis = str(getattr(realization, "axis", "pp"))
        pipeline_ranks = params.get("pipeline_ranks")
        if pipeline_ranks is None and self.state is not None:
            pipeline_ranks = _derive_pipeline_ranks(self.state, axis)
        if not pipeline_ranks:
            world_size = int(self._objects.get("world_size", os.environ.get("WORLD_SIZE", "1")))
            pipeline_ranks = tuple(range(world_size))
        try:
            from fluidft.backend.pytorch.pipeline import PipelineRuntime

            runtime = PipelineRuntime(
                layer_factory=layer_factory,
                num_layers=int(num_layers),
                pipeline_ranks=tuple(int(r) for r in pipeline_ranks),
                device=params.get("device"),
            )
        except Exception as exc:
            import logging

            logging.getLogger(__name__).warning(
                "PipelineRuntime auto-attach failed (%s); leaving session._objects['pipeline_runtime'] unbound",
                exc,
            )
            return
        self._objects["pipeline_runtime"] = runtime

    def prepare(self, *objects: Any, **named: Any):
        if named:
            self._objects.update(named)
            if "dataloader" in named:
                self._objects["loader"] = named["dataloader"]
            if len(named) == 1:
                return next(iter(named.values()))
            return tuple(named.values())
        if len(objects) == 1:
            return objects[0]
        return objects

    def register_state(self, **objects: Any) -> dict[str, Any]:
        """Register live Python objects that must survive an in-process rebuild."""

        self._registered_state.update(objects)
        self._objects.update(objects)
        if "dataloader" in objects and "loader" not in objects:
            self._objects["loader"] = objects["dataloader"]
        if "loader" in objects and "dataloader" not in objects:
            self._objects["dataloader"] = objects["loader"]
        dtensors = dict(self._objects.get("dtensors", {}) or {})
        dtensors.update(_collect_dtensors(objects))
        if dtensors:
            self._objects["dtensors"] = dtensors
        param_fqns = _parameter_fqns(objects.get("model"))
        if param_fqns:
            self._objects["param_fqns_by_id"] = param_fqns
        return dict(self._registered_state)

    def run(
        self,
        train_fn,
        *,
        total_steps: int,
        recovery_max_attempts: int = 10,
        **kwargs: Any,
    ) -> Any:
        """Run ``train_fn`` and recover in-process from recognized rank loss."""

        result = None
        while self._last_committed_step + 1 < int(total_steps):
            start_step = self._last_committed_step + 1
            mesh = self._objects.get("mesh") or (self.state.mesh if self.state is not None else None)
            call_kwargs = {
                **self._registered_state,
                **kwargs,
                "start_step": start_step,
                "end_step": int(total_steps),
            }
            try:
                result = train_fn(self, mesh, **call_kwargs)
                break
            except RecoveryRequested as exc:
                self._recover_from_live_failure(exc.event, recovery_max_attempts=recovery_max_attempts)
            except RuntimeError as exc:
                if not _looks_like_distributed_failure(exc):
                    raise
                event = self._event_from_exception(exc)
                self._recover_from_live_failure(event, recovery_max_attempts=recovery_max_attempts)
        return result

    def prepare_ddp(
        self,
        *,
        model: Any,
        optimizer: Any,
        dataset: Any | None = None,
        dataloader: Any | None = None,
        scheduler: Any | None = None,
        batch_size: int | None = None,
    ):
        from fluidft.backend.pytorch.adapter import PyTorchBackendAdapter

        adapter = PyTorchBackendAdapter(policy=self.policy, session=self)
        self._objects["backend_adapter"] = adapter
        prepared = adapter.prepare_ddp(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            dataset=dataset,
            dataloader=dataloader,
            batch_size=batch_size,
        )
        self._objects.update(
            {
                "model": prepared.model,
                "optimizer": prepared.optimizer,
                "scheduler": prepared.scheduler,
                "loader": prepared.loader,
                "sampler": prepared.sampler,
                "ddp_state": prepared.ddp_state,
            }
        )
        return prepared.as_tuple()

    def loader(self, dataloader: Iterable[Any]) -> Iterable[Any]:
        return dataloader

    def boundary(self, name: str = "train_step", **metadata: Any) -> Boundary:
        return Boundary(self, name=name, **metadata)

    def _boundary_enter(self, snapshot: BoundarySnapshot) -> None:
        event = self._pending_recovery_event()
        if event is not None:
            step = int(snapshot.metadata.get("step", snapshot.global_step))
            raise RecoveryRequested(step, event)
        self._boundaries.append(snapshot)
        if self.state is not None:
            from dataclasses import replace
            from fluidft.core.state import BoundaryStack

            self.state = replace(
                self.state,
                boundaries=BoundaryStack(tuple(self._boundaries)),
            )

    def _boundary_exit(self, _name: str, committed: bool) -> None:
        if committed:
            self.global_step += 1
            snapshot = self._boundaries[-1] if self._boundaries else None
            if snapshot is not None:
                try:
                    self._last_committed_step = int(snapshot.metadata.get("step", self.global_step - 1))
                except Exception:
                    self._last_committed_step = self.global_step - 1

    def should_checkpoint(self, every_steps: int | None = None) -> bool:
        if every_steps is None:
            every_steps = int(self.policy.metadata.get("checkpoint_interval_steps", 0) or 0)
        return every_steps > 0 and self.global_step > 0 and self.global_step % every_steps == 0

    def maybe_async_checkpoint(self, every_steps: int = 500):
        if self.should_checkpoint(every_steps):
            return self.checkpoint_async()
        return None

    def checkpoint_async(self, path: str | Path | None = None):
        from fluidft.backend.pytorch.dcp import DCPCheckpointManager

        if self._checkpoint_manager is None:
            directory = path or self.policy.metadata.get("checkpoint_dir", "./ckpts")
            self._checkpoint_manager = DCPCheckpointManager(directory)
        fluid_state = {"epoch": self.epoch, "global_step": self.global_step}
        sampler = self._objects.get("sampler")
        if sampler is not None and hasattr(sampler, "state_dict"):
            fluid_state["sampler"] = sampler.state_dict()
        try:
            import torch

            fluid_state["rng_cpu"] = torch.get_rng_state().tolist()
            if torch.cuda.is_available():
                fluid_state["rng_cuda"] = [
                    item.tolist() for item in torch.cuda.get_rng_state_all()
                ]
        except Exception:
            pass
        if self.state is not None:
            fluid_state["shard_maps"] = {
                key: value.as_dict()
                for key, value in self.state.shard_maps.items()
                if hasattr(value, "as_dict")
            }
            if "shard_map" in self.state.metadata:
                fluid_state["shard_map"] = self.state.metadata["shard_map"]
        return self._checkpoint_manager.async_save(
            step=self.global_step,
            model=self._objects.get("model"),
            optimizer=self._objects.get("optimizer"),
            scheduler=self._objects.get("scheduler"),
            fluid_state=fluid_state,
        )

    def apply_fluid_state(self, fluid_state: dict[str, Any] | None) -> None:
        if not fluid_state:
            return
        self.epoch = int(fluid_state.get("epoch", self.epoch))
        self.global_step = int(fluid_state.get("global_step", self.global_step))
        sampler = self._objects.get("sampler")
        if sampler is not None and hasattr(sampler, "load_state_dict") and fluid_state.get("sampler"):
            sampler.load_state_dict(dict(fluid_state["sampler"]))
        try:
            import torch

            if "rng_cpu" in fluid_state:
                torch.set_rng_state(torch.tensor(fluid_state["rng_cpu"], dtype=torch.uint8))
            if "rng_cuda" in fluid_state and torch.cuda.is_available():
                states = [
                    torch.tensor(item, dtype=torch.uint8, device="cuda")
                    for item in fluid_state["rng_cuda"]
                ]
                torch.cuda.set_rng_state_all(states)
        except Exception:
            pass
        if self.state is not None and fluid_state.get("shard_maps"):
            from fluidft.core.state import ShardMap

            self.state = replace(
                self.state,
                epoch=self.epoch,
                shard_maps={
                    str(key): ShardMap.from_dict(value)
                    for key, value in dict(fluid_state["shard_maps"]).items()
                },
            )

    def recover(
        self,
        events: ResourceEvent | list[ResourceEvent] | tuple[ResourceEvent, ...],
        *,
        execute: bool = False,
    ) -> RecoveryDecision:
        if self.state is None:
            world_size = int(self._objects.get("world_size", 1))
            self.state = simple_dp_state(world_size, policy=self.policy)
        if isinstance(events, ResourceEvent):
            event_batch = (events,)
        else:
            event_batch = tuple(events)
        assert self.solver is not None
        backend_features = _backend_features(self.backend, self._objects.get("backend_adapter"))
        if backend_features:
            self.solver.backend_features = backend_features
        decision = self.solver.plan(self.state, event_batch)
        if execute and decision.ok:
            from fluidft.runtime.executor import RecoveryPlanExecutor

            executor = RecoveryPlanExecutor(
                session=self,
                backend=self._objects.get("backend_adapter", self.backend),
            )
            record = executor.execute(decision.plan)
            self._last_execution = record
            if record.committed:
                self.state = record.plan.target_state
                self.epoch = self.state.epoch
            decision = replace(decision, plan=record.plan)
        elif decision.ok:
            self.state = decision.plan.target_state
            self.epoch = self.state.epoch
        return decision

    def _pending_recovery_event(self) -> ResourceEvent | None:
        explicit = self._objects.pop("recovery_event", None)
        if isinstance(explicit, ResourceEvent):
            return explicit
        if isinstance(explicit, dict):
            return _resource_event_from_payload(explicit)

        signal_path = (
            self._objects.get("failure_signal_path")
            or os.environ.get("FLUIDFT_FAILURE_SIGNAL_PATH")
            or os.environ.get("FLUIDFT_SIGNAL_PATH")
        )
        if signal_path and Path(signal_path).exists():
            try:
                path = Path(signal_path)
                marker = (str(path), path.stat().st_mtime_ns)
                if self._objects.get("_last_failure_signal_marker") == marker:
                    return None
                payload = json.loads(path.read_text())
                self._objects["_last_failure_signal_marker"] = marker
                return _resource_event_from_payload(payload)
            except Exception:
                pass

        control = self._control_plane
        if control is not None:
            for method_name in ("events_after", "poll_events", "events"):
                method = getattr(control, method_name, None)
                if method is None:
                    continue
                try:
                    events = method(0) if method_name == "events_after" else method()
                except Exception:
                    continue
                for item in events or ():
                    kind = str(item.get("kind") or item.get("event") or "")
                    if kind in {"rank_failed", "trainer_exited", "loss", "node_loss"}:
                        return _resource_event_from_payload(item)
        return None

    def _event_from_exception(self, exc: RuntimeError) -> ResourceEvent:
        pending = self._pending_recovery_event()
        if pending is not None:
            return pending
        failed = self._objects.get("failed_ranks")
        subject = str(failed[0]) if failed else "unknown"
        return ResourceEvent.loss(subject, error=repr(exc), source="runtime_error")

    def _recover_from_live_failure(
        self,
        event: ResourceEvent,
        *,
        recovery_max_attempts: int,
    ) -> RecoveryDecision:
        self._recovery_attempts += 1
        if self._recovery_attempts > int(recovery_max_attempts):
            raise RuntimeError(f"recovery attempts exceeded {recovery_max_attempts}") from None
        self._objects["last_recovery_event"] = event
        failed = tuple(int(subject) for subject in event.subjects if str(subject).isdigit())
        if failed:
            from fluidft.runtime.rendezvous import current_survivors

            self._objects["failed_ranks"] = failed
            self._objects["survivors"] = current_survivors(
                failed_ranks=failed,
                world_size=int(self._objects.get("world_size", os.environ.get("WORLD_SIZE", "1"))),
            )
        decision = self.recover(event, execute=True)
        if not decision.ok:
            raise RuntimeError(
                "FluidFT recovery planning failed: "
                f"{getattr(decision.plan, 'explanation', 'no explanation available')}; "
                f"event={event.id} subjects={tuple(event.subjects)}; "
                f"{_decision_failure_summary(decision)}"
            )
        self._refresh_registered_model_after_recovery()
        return decision

    def _refresh_registered_model_after_recovery(self) -> None:
        model = self._registered_state.get("model") or self._objects.get("model")
        survivors = tuple(int(rank) for rank in self._objects.get("survivors", ()) or ())
        current_rank = int(os.environ.get("RANK", "0"))
        if len(survivors) <= 1 and (not survivors or current_rank in survivors):
            unwrapped = getattr(model, "module", model)
            if unwrapped is not None:
                self._registered_state["model"] = unwrapped
                self._objects["model"] = unwrapped
            return
        handles = dict(self._objects.get("pg_handles", {}) or {})
        process_groups = [handle for handle in handles.values() if not isinstance(handle, dict)]
        if model is None or not process_groups:
            return
        try:
            import torch
            from torch.nn.parallel import DistributedDataParallel as DDP

            if not isinstance(model, DDP):
                return
            local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
            device_ids = [local_rank] if torch.cuda.is_available() else None
            refreshed = DDP(model.module, device_ids=device_ids, process_group=process_groups[0])
        except Exception:
            return
        self._registered_state["model"] = refreshed
        self._objects["model"] = refreshed


def session(
    *,
    policy: RecoveryPolicy | None = None,
    backend: str | Any = "pytorch",
    job_name: str = "fluid-job",
    state: LayoutState | None = None,
    control: str | None = None,
    bootstrap_addr: str | None = None,
    agent_socket: str | None = None,
    control_store: str | None = None,
) -> FluidSession:
    return FluidSession(
        policy=policy or RecoveryPolicy(),
        backend=backend,
        job_name=job_name,
        state=state,
        control=control,
        bootstrap_addr=bootstrap_addr,
        agent_socket=agent_socket,
        control_store=control_store,
    )


def _rank_env() -> tuple[int, int, int]:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    return rank, world_size, local_rank


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _run_dir(job_name: str) -> Path:
    return Path(tempfile.gettempdir()) / "fluidft" / str(job_name)


def _open_log(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("a")


def _wait_http_health(base_url: str, *, timeout_s: float) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with request.urlopen(f"{base_url.rstrip('/')}/healthz", timeout=0.5) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(0.05)
    raise RuntimeError(f"FluidFT control aggregator did not become healthy at {base_url}")


def _wait_etcd_health(endpoints: list[str], *, timeout_s: float) -> None:
    if not endpoints:
        return
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        healthy = 0
        for endpoint in endpoints:
            try:
                with request.urlopen(f"{endpoint.rstrip('/')}/health", timeout=0.5) as response:
                    if response.status == 200:
                        healthy += 1
            except Exception:
                continue
        if healthy > len(endpoints) // 2:
            return
        time.sleep(0.1)
    raise RuntimeError("FluidFT managed etcd did not reach quorum health")


def _terminate_process(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)


def _derive_pipeline_ranks(state: LayoutState, axis: str) -> tuple[int, ...]:
    """Mirror of `realization/base.py:1452-1464` rank derivation: the unique
    pp-axis coordinates' first device-id representatives, restricted to the
    pp axis on multi-axis meshes."""
    mesh = state.mesh
    if axis not in mesh.axis_names:
        return ()
    pp_index = mesh.axis_names.index(axis)
    shape = mesh.shape
    seen: set[int] = set()
    out: list[int] = []
    for linear_index, device_id in enumerate(mesh.device_ids):
        if not str(device_id).isdigit():
            continue
        remaining = linear_index
        reversed_coords: list[int] = []
        for size in reversed(shape):
            reversed_coords.append(remaining % size)
            remaining //= size
        coord = tuple(reversed(reversed_coords))
        pp_value = coord[pp_index]
        if pp_value in seen:
            continue
        seen.add(pp_value)
        out.append(int(device_id))
    return tuple(out)


def _realization_spec(realization: Any) -> RealizationSpec:
    return RealizationSpec(
        name=str(getattr(realization, "name", getattr(realization, "kind", "custom"))),
        kind=str(getattr(realization, "kind", getattr(realization, "name", "custom"))),
        axes=tuple(getattr(realization, "axes", ())),
        params=dict(getattr(realization, "params", {}) or {}),
        backend=str(getattr(realization, "backend", "pytorch")),
    )


def _backend_features(*candidates: Any) -> set[str]:
    for candidate in candidates:
        if candidate is None:
            continue
        features = getattr(candidate, "backend_features", None)
        if callable(features):
            features = features()
        if features is not None and not isinstance(candidate, str):
            return set(features)
    return set()


def _looks_like_distributed_failure(exc: RuntimeError) -> bool:
    text = repr(exc).lower()
    needles = (
        "nccl",
        "processgroup",
        "process group",
        "distbackenderror",
        "connection reset",
        "connection closed",
        "rank",
    )
    return any(item in text for item in needles)


def _decision_failure_summary(decision: RecoveryDecision) -> str:
    details: list[str] = []
    for plan in tuple(decision.candidates)[:3]:
        cert = getattr(plan, "certificate", None)
        failed = []
        for item in getattr(cert, "items", ()) or ():
            if not getattr(item, "ok", False):
                failed.append(f"{getattr(item, 'name', 'unknown')}={getattr(item, 'reason', '')}")
        if failed:
            details.append(f"{getattr(plan, 'id', 'plan')} failed[{'; '.join(failed[:4])}]")
        else:
            details.append(f"{getattr(plan, 'id', 'plan')} rejected")
    return "candidates=" + (" | ".join(details) if details else "none")


def _resource_event_from_payload(payload: dict[str, Any]) -> ResourceEvent:
    failed = payload.get("failed_rank", payload.get("victim", payload.get("rank", payload.get("subject"))))
    if isinstance(failed, (list, tuple)) and failed:
        failed = failed[0]
    subject = "unknown" if failed is None else str(failed)
    return ResourceEvent.loss(
        subject,
        source=str(payload.get("event") or payload.get("kind") or "failure_signal"),
        payload=dict(payload),
    )


def _collect_dtensors(objects: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}

    def visit(prefix: str, value: Any) -> None:
        if value is None:
            return
        if _is_dtensor(value):
            out[prefix] = value
            return
        if isinstance(value, dict):
            for key, item in value.items():
                visit(f"{prefix}.{key}" if prefix else str(key), item)
            return
        if isinstance(value, (list, tuple)):
            for idx, item in enumerate(value):
                visit(f"{prefix}.{idx}" if prefix else str(idx), item)
            return
        for method_name in ("named_parameters", "named_buffers"):
            method = getattr(value, method_name, None)
            if method is None:
                continue
            try:
                for name, tensor in method():
                    if _is_dtensor(tensor):
                        visit(f"{prefix}.{name}" if prefix else str(name), tensor)
            except Exception:
                continue
        state = getattr(value, "state", None)
        if isinstance(state, dict):
            for param, slots in state.items():
                if not isinstance(slots, dict):
                    continue
                param_name = getattr(param, "_fluidft_fqn", str(id(param)))
                for slot_name, slot_value in slots.items():
                    if _is_dtensor(slot_value):
                        visit(f"{prefix}.{param_name}.{slot_name}", slot_value)

    for name, obj in objects.items():
        visit(str(name), obj)
    return out


def _is_dtensor(value: Any) -> bool:
    return hasattr(value, "redistribute") and hasattr(value, "device_mesh") and hasattr(value, "placements")


def _parameter_fqns(model: Any) -> dict[int, str]:
    if model is None:
        return {}
    fn = getattr(model, "named_parameters", None)
    if fn is None:
        return {}
    out: dict[int, str] = {}
    try:
        for name, param in fn():
            out[id(param)] = str(name)
            try:
                setattr(param, "_fluidft_fqn", str(name))
            except Exception:
                pass
    except Exception:
        return {}
    return out


__all__ = ["FluidSession", "RecoveryRequested", "session"]
