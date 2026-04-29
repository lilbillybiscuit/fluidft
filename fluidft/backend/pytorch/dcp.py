"""PyTorch Distributed Checkpoint manager with committed registry semantics."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict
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
        _load_checkpoint(record.path, model, optimizer, scheduler)
        return record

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
        records = [item for item in self.registry.records if item.id != record.id]
        records.append(record)
        self.registry = CheckpointRegistry(tuple(records))
        self._save_registry()

    def _load_registry(self) -> CheckpointRegistry:
        if not self.registry_path.exists():
            return CheckpointRegistry()
        data = json.loads(self.registry_path.read_text())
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
        self.registry_path.write_text(json.dumps(payload, indent=2, sort_keys=True))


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
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for checkpoint save") from exc
    Path(path).mkdir(parents=True, exist_ok=True)
    state = {"fluid": fluid_state}
    if model is not None:
        state["model"] = model.state_dict()
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    torch.save(state, str(Path(path) / "state.pt"))


def _load_checkpoint(path: str, model: Any, optimizer: Any, scheduler: Any) -> dict[str, Any]:
    import torch

    state = torch.load(str(Path(path) / "state.pt"), map_location="cpu")
    if model is not None and "model" in state:
        model.load_state_dict(state["model"])
    if optimizer is not None and "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and "scheduler" in state:
        scheduler.load_state_dict(state["scheduler"])
    return state


__all__ = ["DCPCheckpointManager"]
