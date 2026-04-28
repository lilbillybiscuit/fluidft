"""Framework-neutral recovery runtime contracts.

These types describe the seam between FluidFT's planner/control plane and a
framework-specific runtime such as PyTorch or JAX. They deliberately avoid
importing framework packages so Layers 1-3 remain backend-independent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol


class BoundaryPhase(str, Enum):
    """Observable phases inside a recoverable training step."""

    READY = "ready"
    FORWARD = "forward"
    BACKWARD = "backward"
    OPTIMIZER_STEP = "optimizer_step"
    COMMITTED = "committed"
    RECOVERING = "recovering"

    @property
    def rollback_safe(self) -> bool:
        """Whether FluidFT can discard current-step work and replay safely."""
        return self in {
            BoundaryPhase.READY,
            BoundaryPhase.FORWARD,
            BoundaryPhase.BACKWARD,
        }


@dataclass(frozen=True)
class FrameworkCapabilities:
    """Feature flags exposed by a concrete backend adapter."""

    name: str
    survivor_pg_rebuild: bool = False
    mid_collective_abort: bool = False
    ddp_rebind: bool = False
    dtensor_reshard: bool = False
    fsdp_reshard: bool = False
    jax_mesh_rebuild: bool = False
    pjit_recompile: bool = False
    optimizer_migration: bool = False
    transactional_optimizer_step: bool = False
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class TensorLayoutChange:
    """One tensor's placement change inside a layout transition."""

    fqn: str
    old_placement: str
    new_placement: str
    optimizer_rule: str = "reshard"


@dataclass(frozen=True)
class LayoutPlan:
    """Framework-neutral layout plan generated from a FluidFT transition."""

    transition: str
    old_mesh: str
    new_mesh: str
    survivor_ranks: tuple[int, ...] = ()
    tensor_changes: tuple[TensorLayoutChange, ...] = ()
    required_collectives: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RecoveryEvent:
    """Structured framework-to-FluidFT recovery signal."""

    kind: str
    phase: BoundaryPhase
    boundary_id: str
    failed_ranks: tuple[int, ...] = ()
    collective_id: str | None = None
    transition: str | None = None
    safe_to_replay: bool | None = None
    payload: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.safe_to_replay is None:
            object.__setattr__(self, "safe_to_replay", self.phase.rollback_safe)


class RecoveryRuntime(Protocol):
    """Minimum framework-runtime hooks required by full FluidFT recovery."""

    @property
    def capabilities(self) -> FrameworkCapabilities:
        ...

    def snapshot_boundary(self, boundary_id: str) -> None:
        ...

    def rollback_boundary(self, boundary_id: str) -> None:
        ...

    def abort_collectives(self, event: RecoveryEvent) -> None:
        ...

    def rebuild_membership(self, survivor_ranks: tuple[int, ...]) -> None:
        ...

    def apply_layout_plan(self, plan: LayoutPlan) -> None:
        ...

    def rebind_training_runtime(self) -> None:
        ...

    def commit_boundary(self, boundary_id: str) -> None:
        ...


__all__ = [
    "BoundaryPhase",
    "FrameworkCapabilities",
    "LayoutPlan",
    "RecoveryEvent",
    "RecoveryRuntime",
    "TensorLayoutChange",
]
