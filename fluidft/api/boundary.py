"""Recoverable training boundary metadata."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class BoundarySnapshot:
    name: str
    epoch: int
    global_step: int
    metadata: dict[str, Any] = field(default_factory=dict)


class Boundary:
    def __init__(self, session: Any, name: str = "train_step", **metadata: Any) -> None:
        self.session = session
        self.name = name
        self.metadata = metadata
        self.snapshot: BoundarySnapshot | None = None

    def __enter__(self) -> "Boundary":
        metadata = dict(self.metadata)
        try:
            import numpy as np  # type: ignore

            metadata["numpy_rng_state"] = repr(np.random.get_state()[1][:4])
        except Exception:
            pass
        try:
            import torch

            metadata["torch_rng_cpu"] = torch.get_rng_state().tolist()[:8]
            if torch.cuda.is_available():
                metadata["torch_rng_cuda_all"] = [
                    item.tolist()[:8] for item in torch.cuda.get_rng_state_all()
                ]
        except Exception:
            pass
        metadata["python_rng_state"] = repr(random.getstate()[1][:4])
        objects = getattr(self.session, "_objects", {})
        sampler = objects.get("sampler")
        scheduler = objects.get("scheduler")
        loader = objects.get("loader")
        if sampler is not None and hasattr(sampler, "state_dict"):
            try:
                metadata["sampler_state"] = sampler.state_dict()
            except Exception as exc:
                metadata["sampler_state_error"] = repr(exc)
        if scheduler is not None and hasattr(scheduler, "state_dict"):
            try:
                metadata["scheduler_state"] = scheduler.state_dict()
            except Exception as exc:
                metadata["scheduler_state_error"] = repr(exc)
        if loader is not None:
            metadata["dataloader_type"] = type(loader).__name__
        metadata["active_layout_id"] = getattr(getattr(self.session, "state", None), "metadata", {}).get(
            "active_layout_id"
        )
        self.snapshot = BoundarySnapshot(
            name=self.name,
            epoch=getattr(self.session, "epoch", 0),
            global_step=getattr(self.session, "global_step", 0),
            metadata=metadata,
        )
        self.session._boundary_enter(self.snapshot)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.session._boundary_exit(self.name, exc_type is None)


__all__ = ["Boundary", "BoundarySnapshot"]
