"""JSON-backed checkpoint registry."""

from __future__ import annotations

from fluidft.backend.pytorch.dcp import DCPCheckpointManager
from fluidft.core.state import CheckpointRecord, CheckpointRegistry


__all__ = ["CheckpointRecord", "CheckpointRegistry", "DCPCheckpointManager"]
