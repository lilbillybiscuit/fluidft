"""Transition IR and lifecycle states for FluidFT."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from fluidft.core.certificates import Certificate
from fluidft.core.state import LayoutState


class PlanState(str, Enum):
    DRAFT = "draft"
    PREPARED = "prepared"
    STAGED = "staged"
    COMMITTING = "committing"
    COMMITTED = "committed"
    ABORTED = "aborted"
    FAILED = "failed"


class OpKind(str, Enum):
    MARK_FAILED = "mark_failed"
    MARK_DEGRADED = "mark_degraded"
    LEASE_DEVICES = "lease_devices"
    LEASE_SPARE = "lease_spare"
    ADMIT_UNIT = "admit_unit"
    HOLD_SPARE = "hold_spare"
    QUIESCE = "quiesce"
    ABORT_BOUNDARY = "abort_boundary"
    RESTORE_BOUNDARY = "restore_boundary"
    COPY_REGION = "copy_region"
    COPY_SHARD_FROM_PEER = "copy_shard_from_peer"
    REPARTITION_REGION = "repartition_region"
    REBIND_REGION = "rebind_region"
    REBUILD_GROUP = "rebuild_group"
    BUILD_PER_REPLICA_TP_GROUP = "build_per_replica_tp_group"
    BUILD_DEVICE_MESH = "build_device_mesh"
    RESHARD_DTENSOR = "reshard_dtensor"
    REBUILD_LOCAL_MODULES = "rebuild_local_modules"
    VALIDATE_SHARD_MAP = "validate_shard_map"
    INSTALL_DDP_HOOK = "install_ddp_hook"
    INSTALL_LOGICAL_REDUCER = "install_logical_reducer"
    UPDATE_SAMPLER_WEIGHTS = "update_sampler_weights"
    LOAD_CHECKPOINT = "load_checkpoint"
    WAIT_CHECKPOINT_COMMIT = "wait_checkpoint_commit"
    COMMIT_EPOCH = "commit_epoch"
    FAIL_CLOSED = "fail_closed"
    EXIT_FOR_RESTART = "exit_for_restart"
    MIGRATE_PP_LAYERS = "migrate_pp_layers"
    REBUILD_PIPELINE_SCHEDULE = "rebuild_pipeline_schedule"
    UPDATE_PIPELINE_RANKS = "update_pipeline_ranks"


@dataclass(frozen=True)
class TransitionIROp:
    id: str
    kind: OpKind | str
    inputs: dict[str, Any] = field(default_factory=dict)
    preconditions: tuple[str, ...] = ()
    postconditions: tuple[str, ...] = ()
    compensating_op: "TransitionIROp | None" = None
    destructive: bool = False

    def as_dict(self) -> dict[str, Any]:
        kind = self.kind.value if isinstance(self.kind, OpKind) else str(self.kind)
        return {
            "id": self.id,
            "kind": kind,
            "inputs": dict(self.inputs),
            "preconditions": list(self.preconditions),
            "postconditions": list(self.postconditions),
            "compensating_op": None
            if self.compensating_op is None
            else self.compensating_op.as_dict(),
            "destructive": self.destructive,
        }


@dataclass(frozen=True)
class CostEstimate:
    terms: dict[str, float] = field(default_factory=dict)
    score: float = 0.0


@dataclass(frozen=True)
class RecoveryPlan:
    id: str
    action: str
    target_state: LayoutState
    ops: tuple[TransitionIROp, ...]
    certificate: Certificate
    cost: CostEstimate
    state: PlanState = PlanState.DRAFT
    explanation: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def transition(self, state: PlanState | str) -> "RecoveryPlan":
        from dataclasses import replace

        next_state = state if isinstance(state, PlanState) else PlanState(str(state))
        allowed = {
            PlanState.DRAFT: {PlanState.PREPARED, PlanState.ABORTED, PlanState.FAILED},
            PlanState.PREPARED: {PlanState.STAGED, PlanState.ABORTED, PlanState.FAILED},
            PlanState.STAGED: {PlanState.COMMITTING, PlanState.ABORTED, PlanState.FAILED},
            PlanState.COMMITTING: {PlanState.COMMITTED, PlanState.FAILED},
            PlanState.COMMITTED: set(),
            PlanState.ABORTED: set(),
            PlanState.FAILED: set(),
        }
        if next_state not in allowed[self.state]:
            raise ValueError(f"invalid plan transition: {self.state.value} -> {next_state.value}")
        return replace(self, state=next_state)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "action": self.action,
            "state": self.state.value,
            "ops": [op.as_dict() for op in self.ops],
            "certificate": self.certificate.as_dict(),
            "cost": {"score": self.cost.score, "terms": dict(self.cost.terms)},
            "explanation": self.explanation,
            "metadata": dict(self.metadata),
            "target": {
                "epoch": self.target_state.epoch,
                "active_devices": sorted(self.target_state.active_devices),
                "mesh_shape": list(self.target_state.mesh.shape),
            },
        }


__all__ = ["CostEstimate", "OpKind", "PlanState", "RecoveryPlan", "TransitionIROp"]
