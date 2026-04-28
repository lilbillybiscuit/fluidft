"""Parallelism-realization plugins for the recovery-layout compiler."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from fluidft.compute.axes import Replicated, Sharded, Staged
from fluidft.compute.objects import DeviceState
from fluidft.compute.state import TrainingState
from fluidft.compute.transitions import CheckpointFallback, DropUnit, Rebalance, RepartitionStage, Swap
from fluidft.recovery.ir import TransitionIROp, ops_from_plan_strings
from fluidft.recovery.policy import RecoveryPolicy
from fluidft.recovery.state import FaultBatch, RuntimeState


@dataclass(frozen=True)
class LayoutCandidate:
    """One feasible target layout plus the migration needed to reach it."""

    id: str
    action: str
    realization: str
    transition: Any
    target_state: TrainingState
    plan_ops: tuple[TransitionIROp, ...]
    required_capabilities: tuple[str, ...] = ()
    required_sources: tuple[str, ...] = ()
    cost_terms: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class Realization(Protocol):
    name: str

    def propose(
        self,
        state: RuntimeState,
        faults: FaultBatch,
        policy: RecoveryPolicy,
    ) -> tuple[LayoutCandidate, ...]:
        ...


def _apply_candidate(
    *,
    transition: Any,
    state: RuntimeState,
    action: str,
    realization: str,
    required_capabilities: tuple[str, ...] = (),
    required_sources: tuple[str, ...] = (),
    cost_terms: dict[str, float] | None = None,
    metadata: dict[str, Any] | None = None,
) -> LayoutCandidate | None:
    if not transition.is_valid(state.training):
        return None
    try:
        result = transition.apply(state.training)
    except (NotImplementedError, ValueError):
        return None
    target = result.new_state if result.new_state is not None else state.training
    mesh_shape = "x".join(str(x) for x in target.mesh.shape)
    candidate_id = f"{realization}:{action}:{type(transition).__name__}:{mesh_shape}"
    return LayoutCandidate(
        id=candidate_id,
        action=action,
        realization=realization,
        transition=transition,
        target_state=target,
        plan_ops=ops_from_plan_strings(result.plan),
        required_capabilities=required_capabilities,
        required_sources=required_sources,
        cost_terms=cost_terms or {},
        metadata=metadata or {},
    )


def _faulted_devices(state: RuntimeState, faults: FaultBatch):
    failed = set(state.failed_device_ids(faults))
    return [d for d in state.mesh.devices if d.id in failed]


def _degraded_devices(state: RuntimeState, faults: FaultBatch):
    out = []
    for event in faults.events:
        if event.kind == "degrade" and event.device_ids:
            device = next((d for d in state.mesh.devices if d.id == event.device_ids[0]), None)
            if device is not None:
                out.append((device, event.alpha if event.alpha is not None else 1.0))
    return out


@dataclass(frozen=True)
class DataParallelRealization:
    name: str = "data_parallel"

    def propose(
        self,
        state: RuntimeState,
        faults: FaultBatch,
        policy: RecoveryPolicy,
    ) -> tuple[LayoutCandidate, ...]:
        candidates: list[LayoutCandidate] = []
        spares = [d for d in state.training.devices if d.state is DeviceState.SPARE]
        for failed in _faulted_devices(state, faults):
            if policy.allows("swap"):
                for spare in spares:
                    cand = _apply_candidate(
                        transition=Swap(failed=failed, spare=spare),
                        state=state,
                        action="swap",
                        realization=self.name,
                        required_capabilities=("survivor_pg_rebuild",),
                        required_sources=("peer_replica",),
                        cost_terms={"recovery_time": 2.0, "data_movement": 1.0},
                    )
                    if cand is not None:
                        candidates.append(cand)

            for axis in state.mesh.axes:
                binding = state.parallelism.binding_for(axis.name) if state.parallelism else None
                if not isinstance(axis.type, Replicated) and not (
                    binding is not None and binding.role == "data"
                ):
                    continue
                if axis.size < max(2, policy.min_replicas):
                    continue
                if not policy.allows("drop_replica"):
                    continue
                position = state.mesh.position(failed, axis.name)
                cand = _apply_candidate(
                    transition=DropUnit(axis_name=axis.name, axis_position=position),
                    state=state,
                    action="drop_replica",
                    realization=self.name,
                    required_capabilities=("survivor_pg_rebuild",),
                    cost_terms={
                        "rollback": 1.0,
                        "lost_capacity": 1.0 / max(axis.size, 1),
                        "recovery_time": 1.0,
                    },
                    metadata={"axis": axis.name, "position": position},
                )
                if cand is not None:
                    candidates.append(cand)

        for degraded, alpha in _degraded_devices(state, faults):
            if not policy.allows("rebalance"):
                continue
            cand = _apply_candidate(
                transition=Rebalance(new_omega={degraded.id: float(alpha)}),
                state=state,
                action="rebalance",
                realization=self.name,
                cost_terms={"steady_state_slowdown": max(0.0, 1.0 - float(alpha))},
                metadata={"device_id": degraded.id, "alpha": float(alpha)},
            )
            if cand is not None:
                candidates.append(cand)
        return tuple(candidates)


@dataclass(frozen=True)
class PipelineParallelRealization:
    name: str = "pipeline_parallel"

    def propose(
        self,
        state: RuntimeState,
        faults: FaultBatch,
        policy: RecoveryPolicy,
    ) -> tuple[LayoutCandidate, ...]:
        if not policy.allows("repartition_stage"):
            return ()
        candidates: list[LayoutCandidate] = []
        for failed in _faulted_devices(state, faults):
            for axis in state.mesh.axes:
                binding = state.parallelism.binding_for(axis.name) if state.parallelism else None
                if not isinstance(axis.type, Staged) and not (
                    binding is not None and binding.role == "pipeline"
                ):
                    continue
                if axis.size < 2:
                    continue
                position = state.mesh.position(failed, axis.name)
                source = "dp_peer"
                if binding is not None:
                    source = str(binding.metadata.get("state_source", source))
                cand = _apply_candidate(
                    transition=RepartitionStage(
                        axis_name=axis.name,
                        failed_position=position,
                        state_source=source,
                    ),
                    state=state,
                    action="repartition_stage",
                    realization=self.name,
                    required_capabilities=("survivor_pg_rebuild", "optimizer_migration"),
                    required_sources=(source,),
                    cost_terms={
                        "rollback": 1.0,
                        "lost_capacity": 1.0 / max(axis.size, 1),
                        "recovery_time": 4.0,
                        "data_movement": 2.0,
                        "heterogeneity": 0.5,
                    },
                    metadata={"axis": axis.name, "failed_position": position},
                )
                if cand is not None:
                    candidates.append(cand)
        return tuple(candidates)


@dataclass(frozen=True)
class ShardedRealization:
    """TP/CP/EP-style sharded axes.

    V1 does not pretend live arbitrary resharding is executable in stock
    PyTorch/JAX.  It contributes checkpoint-fallback candidates; future
    backends can replace this with concrete DTensor/JAX lowerings.
    """

    name: str = "sharded_parallel"

    def propose(
        self,
        state: RuntimeState,
        faults: FaultBatch,
        policy: RecoveryPolicy,
    ) -> tuple[LayoutCandidate, ...]:
        if not policy.allows("restore_checkpoint"):
            return ()
        has_sharded_failure = False
        for failed in _faulted_devices(state, faults):
            for axis in state.mesh.axes:
                binding = state.parallelism.binding_for(axis.name) if state.parallelism else None
                if isinstance(axis.type, Sharded) or (
                    binding is not None and binding.role in {"tensor", "context", "expert"}
                ):
                    has_sharded_failure = True
                    break
        if not has_sharded_failure:
            return ()
        return tuple(
            cand
            for cand in [
                _apply_candidate(
                    transition=CheckpointFallback(checkpoint_path=policy.fallback),
                    state=state.mark_faults(faults),
                    action="restore_checkpoint",
                    realization=self.name,
                    required_sources=("checkpoint",),
                    cost_terms={"rollback": 3.0, "recovery_time": 30.0, "data_movement": 10.0},
                    metadata={"reason": "live sharded-axis recovery requires backend lowering"},
                )
            ]
            if cand is not None
        )


@dataclass(frozen=True)
class CheckpointRealization:
    name: str = "checkpoint"

    def propose(
        self,
        state: RuntimeState,
        faults: FaultBatch,
        policy: RecoveryPolicy,
    ) -> tuple[LayoutCandidate, ...]:
        if not policy.allows("restore_checkpoint"):
            return ()
        cand = _apply_candidate(
            transition=CheckpointFallback(checkpoint_path=policy.fallback),
            state=state.mark_faults(faults),
            action="restore_checkpoint",
            realization=self.name,
            required_sources=("checkpoint",),
            cost_terms={"rollback": 3.0, "recovery_time": 30.0, "data_movement": 10.0},
        )
        return () if cand is None else (cand,)


def default_realizations() -> tuple[Realization, ...]:
    return (
        DataParallelRealization(),
        PipelineParallelRealization(),
        ShardedRealization(),
        CheckpointRealization(),
    )


__all__ = [
    "CheckpointRealization",
    "DataParallelRealization",
    "LayoutCandidate",
    "PipelineParallelRealization",
    "Realization",
    "ShardedRealization",
    "default_realizations",
]
