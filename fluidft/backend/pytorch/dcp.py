"""PyTorch Distributed Checkpoint manager with committed registry semantics."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

from fluidft.core.state import CheckpointRecord, CheckpointRegistry, CheckpointStatus


class DCPCheckpointManager:
    def __init__(self, directory: str | Path, max_pending: int = 1) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.max_pending = int(max_pending)
        self.registry_path = self.directory / "registry.json"
        self.registry = self._load_registry()
        self._pending: dict[str, threading.Thread] = {}
        self._local_status: dict[str, CheckpointStatus] = {}
        self.last_fluid_state: dict[str, Any] = {}

    def async_save(
        self,
        *,
        step: int,
        model: Any = None,
        optimizer: Any = None,
        scheduler: Any = None,
        fluid_state: dict[str, Any] | None = None,
    ) -> CheckpointRecord:
        pending = [r for r in self.registry.records if r.status in {CheckpointStatus.REQUESTED, CheckpointStatus.STAGED, CheckpointStatus.UPLOADING}]
        if len(pending) >= self.max_pending:
            return pending[-1]
        checkpoint_id = f"step_{int(step)}"
        path = str(self.directory / checkpoint_id)
        record = CheckpointRecord(
            id=checkpoint_id,
            path=path,
            step=int(step),
            epoch=int((fluid_state or {}).get("epoch", 0)),
            status=CheckpointStatus.REQUESTED,
        )
        self._local_status[checkpoint_id] = CheckpointStatus.REQUESTED
        if self._writes_registry:
            self.registry = self.registry.add(record)
            self._save_registry()
        thread = threading.Thread(
            target=self._save_worker,
            args=(record, model, optimizer, scheduler, fluid_state or {}),
            daemon=True,
        )
        self._pending[checkpoint_id] = thread
        thread.start()
        return record

    def latest_committed(self) -> CheckpointRecord | None:
        self.poll()
        return self.registry.latest_committed()

    def poll(self) -> CheckpointRegistry:
        self.registry = self._load_registry()
        return self.registry

    def restore(
        self,
        checkpoint_id: str | None = None,
        *,
        model: Any = None,
        optimizer: Any = None,
        scheduler: Any = None,
    ) -> CheckpointRecord:
        record = None
        if checkpoint_id is None:
            record = self.latest_committed()
        else:
            for item in self.registry.records:
                if item.id == checkpoint_id:
                    record = item
                    break
        if record is None or not record.committed:
            raise RuntimeError("cannot restore without a committed checkpoint")
        loaded = _load_checkpoint(record.path, model, optimizer, scheduler)
        self.last_fluid_state = dict(loaded.get("fluid", {}) or {})
        return record

    @staticmethod
    def restore_path(
        path: str | Path,
        *,
        model: Any = None,
        optimizer: Any = None,
        scheduler: Any = None,
    ) -> dict[str, Any]:
        checkpoint_dir = Path(path)
        if not checkpoint_dir.exists():
            raise RuntimeError(f"checkpoint path does not exist: {checkpoint_dir}")
        return _load_checkpoint(str(checkpoint_dir), model, optimizer, scheduler)

    def _save_worker(
        self,
        record: CheckpointRecord,
        model: Any,
        optimizer: Any,
        scheduler: Any,
        fluid_state: dict[str, Any],
    ) -> None:
        try:
            staged = _replace_record(record, status=CheckpointStatus.STAGED)
            self._replace(staged)
            uploading = _replace_record(staged, status=CheckpointStatus.UPLOADING)
            self._replace(uploading)
            _save_checkpoint(record.path, model, optimizer, scheduler, fluid_state)
            committed = _replace_record(uploading, status=CheckpointStatus.COMMITTED)
            self._replace(committed)
        except Exception as exc:
            failed = _replace_record(
                record,
                status=CheckpointStatus.FAILED,
                metadata={"error": repr(exc)},
            )
            self._replace(failed)

    def _replace(self, record: CheckpointRecord) -> None:
        self._local_status[record.id] = record.status
        if not self._writes_registry:
            return
        records = [item for item in self.registry.records if item.id != record.id]
        records.append(record)
        self.registry = CheckpointRegistry(tuple(records))
        self._save_registry()

    @property
    def _writes_registry(self) -> bool:
        try:
            import torch.distributed as dist

            return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0
        except Exception:
            return True

    def _load_registry(self) -> CheckpointRegistry:
        if not self.registry_path.exists():
            return CheckpointRegistry()
        raw = self.registry_path.read_text()
        if not raw.strip():
            return self.registry
        data = json.loads(raw)
        records = []
        for item in data.get("records", []):
            records.append(
                CheckpointRecord(
                    id=item["id"],
                    path=item["path"],
                    step=int(item.get("step", 0)),
                    epoch=int(item.get("epoch", 0)),
                    status=CheckpointStatus(item.get("status", "requested")),
                    metadata=dict(item.get("metadata", {})),
                )
            )
        return CheckpointRegistry(tuple(records))

    def _save_registry(self) -> None:
        payload = {
            "records": [
                {
                    "id": record.id,
                    "path": record.path,
                    "step": record.step,
                    "epoch": record.epoch,
                    "status": record.status.value,
                    "metadata": dict(record.metadata),
                }
                for record in self.registry.records
            ]
        }
        tmp_path = self.registry_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
        tmp_path.replace(self.registry_path)


def _replace_record(record: CheckpointRecord, **kwargs: Any) -> CheckpointRecord:
    values = {
        "id": record.id,
        "path": record.path,
        "step": record.step,
        "epoch": record.epoch,
        "status": record.status,
        "metadata": dict(record.metadata),
    }
    values.update(kwargs)
    return CheckpointRecord(**values)


def _save_checkpoint(
    path: str,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    fluid_state: dict[str, Any],
) -> None:
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp

    checkpoint_dir = Path(path)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    state = _state_dict(model, optimizer, scheduler)
    (checkpoint_dir / "fluid_state.json").write_text(
        json.dumps(fluid_state, indent=2, sort_keys=True)
    )
    if not state:
        return
    dist_initialized = dist.is_available() and dist.is_initialized()
    force_no_dist = _force_no_dist()
    no_dist = force_no_dist or not dist_initialized
    if force_no_dist and dist_initialized:
        dcp.save(
            state,
            checkpoint_id=str(checkpoint_dir),
            no_dist=True,
            use_collectives=False,
        )
        return
    response = dcp.async_save(
        state,
        checkpoint_id=str(checkpoint_dir),
        no_dist=no_dist,
        use_collectives=not (force_no_dist and dist_initialized),
    )
    staging = getattr(response, "staging_completion", None)
    if staging is not None:
        staging.result()
    upload = getattr(response, "upload_completion", None)
    if upload is not None:
        upload.result()
    elif hasattr(response, "result"):
        response.result()


def _load_checkpoint(path: str, model: Any, optimizer: Any, scheduler: Any) -> dict[str, Any]:
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp

    checkpoint_dir = Path(path)
    state = _state_dict(model, optimizer, scheduler)
    if state:
        no_dist = _force_no_dist() or not (dist.is_available() and dist.is_initialized())
        dcp.load(state, checkpoint_id=str(checkpoint_dir), no_dist=no_dist)
        if model is not None and "model" in state:
            model.load_state_dict(state["model"])
        if optimizer is not None and "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None and "scheduler" in state:
            scheduler.load_state_dict(state["scheduler"])
    fluid_path = checkpoint_dir / "fluid_state.json"
    fluid_state = json.loads(fluid_path.read_text()) if fluid_path.exists() else {}
    state["fluid"] = fluid_state
    return state


def _state_dict(model: Any, optimizer: Any, scheduler: Any) -> dict[str, Any]:
    state: dict[str, Any] = {}
    if model is not None:
        state["model"] = model.state_dict()
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    return state


def _force_no_dist() -> bool:
    return str(os.environ.get("FLUIDFT_DCP_NO_DIST", "")).lower() in {"1", "true", "yes"}


__all__ = ["DCPCheckpointManager"]
