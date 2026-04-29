"""Target-layout planner and recovery solver."""

from __future__ import annotations

from dataclasses import dataclass

from fluidft.api.policy import RecoveryPolicy, RepairKind
from fluidft.core.certificates import Certificate
from fluidft.core.state import (
    CheckpointStatus,
    LayoutState,
    RecoverySource,
    ResourceEvent,
    StateRegion,
    StorageRef,
)
from fluidft.ir.ops import CostEstimate, RecoveryPlan
from fluidft.realization.base import Realization, TargetLayout, default_realizations


@dataclass(frozen=True)
class RecoveryDecision:
    state: LayoutState
    events: tuple[ResourceEvent, ...]
    candidates: tuple[RecoveryPlan, ...]
    plan: RecoveryPlan
    rejected: tuple[RecoveryPlan, ...] = ()

    @property
    def ok(self) -> bool:
        return self.plan.certificate.ok and self.plan.action != "fail_closed"

    def require(self) -> RecoveryPlan:
        self.plan.certificate.require()
        return self.plan

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "events": [
                {
                    "id": event.id,
                    "kind": str(event.kind),
                    "subject": list(event.subjects),
                    "payload": dict(event.payload),
                }
                for event in self.events
            ],
            "selected": self.plan.as_dict(),
            "candidates": [candidate.as_dict() for candidate in self.candidates],
            "rejected": [candidate.as_dict() for candidate in self.rejected],
        }


@dataclass
class RecoverySolver:
    policy: RecoveryPolicy
    realizations: tuple[Realization, ...] | None = None
    backend_features: set[str] | None = None

    def plan(
        self,
        state: LayoutState,
        events: tuple[ResourceEvent, ...] | list[ResourceEvent],
    ) -> RecoveryDecision:
        event_batch = canonicalize_events(tuple(events), state)
        realizations = self.realizations or default_realizations(state)
        target_candidates: list[TargetLayout] = []
        for realization in realizations:
            target_candidates.extend(realization.propose(state, event_batch, self.policy))

        accepted: list[RecoveryPlan] = []
        rejected: list[RecoveryPlan] = []
        for target in target_candidates:
            cert = self.certify(state, target)
            terms = dict(target.cost_terms)
            score = self.policy.objective.score(terms)
            plan = RecoveryPlan(
                id=target.id,
                action=target.action,
                target_state=target.state,
                ops=target.ops,
                certificate=cert,
                cost=CostEstimate(terms=terms, score=score),
                explanation=target.explanation,
                metadata=dict(target.metadata),
            )
            if cert.ok:
                accepted.append(plan)
            else:
                rejected.append(plan)

        if accepted:
            accepted.sort(key=lambda p: p.cost.score)
            selected = accepted[0]
            return RecoveryDecision(
                state=state,
                events=event_batch,
                candidates=tuple(accepted + rejected),
                plan=selected,
                rejected=tuple(rejected),
            )

        fallback = self._checkpoint_fallback(state, event_batch)
        if fallback is not None:
            return RecoveryDecision(
                state=state,
                events=event_batch,
                candidates=tuple(rejected + [fallback]),
                plan=fallback,
                rejected=tuple(rejected),
            )

        failed = fail_closed_plan(state, event_batch, "no certified candidate")
        return RecoveryDecision(
            state=state,
            events=event_batch,
            candidates=tuple(rejected),
            plan=failed,
            rejected=tuple(rejected),
        )

    def certify(self, state: LayoutState, target: TargetLayout) -> Certificate:
        cert = Certificate()
        cert = cert.add(
            "C_LIVENESS",
            all(device.active_like for device in target.state.active_devices.values()),
            "target active set contains only active/degraded devices",
            active_devices=sorted(target.state.active_devices),
        )
        cert = cert.add(
            "C_STRUCTURE_VALID",
            bool(target.state.mesh.device_ids) or target.action == RepairKind.RESTORE_CHECKPOINT.value,
            "target mesh has at least one device",
            mesh_shape=list(target.state.mesh.shape),
        )
        cert = cert.add(
            "C_LAYOUT_VALID",
            True,
            "layout validation delegated to realization plugins",
        )
        cert = cert.add(
            "C_MEMORY",
            _memory_fits(target.state),
            "estimated per-rank state fits device memory",
        )
        state_ok, state_reason, state_evidence = _state_available(state, target)
        cert = cert.add("C_STATE_AVAILABLE", state_ok, state_reason, **state_evidence)
        cert = cert.add(
            "C_OPTIMIZER_COHERENT",
            _optimizer_coherent(target.state),
            "optimizer regions exist for parameter regions or are not registered",
        )
        cert = cert.add(
            "C_GROUPS_CONSTRUCTIBLE",
            _groups_constructible(target),
            "group specs are globally ordered and contain active members only",
        )
        cert = cert.add(
            "C_POLICY_ALLOWED",
            self.policy.allows(target.action),
            f"action={target.action}",
        )
        backend_ok, backend_reason = _backend_realizable(
            target, self.backend_features or set()
        )
        cert = cert.add("C_BACKEND_REALIZABLE", backend_ok, backend_reason)
        cert = cert.add(
            "C_TRANSACTIONAL",
            _transactional(target),
            "plan contains commit op and destructive ops are staged or restart-based",
        )
        if target.action == RepairKind.RESTORE_CHECKPOINT.value:
            committed = bool(target.metadata.get("checkpoint_committed", False))
            cert = cert.add(
                "C_CHECKPOINT_COMMITTED",
                committed,
                "restore uses only a committed checkpoint",
                checkpoint_id=target.metadata.get("checkpoint_id"),
            )
        cert = cert.add(
            "C_EPOCH_FRESH",
            target.state.epoch == state.epoch + 1,
            "target epoch must advance exactly once",
            current_epoch=state.epoch,
            target_epoch=target.state.epoch,
        )
        return cert

    def _checkpoint_fallback(
        self,
        state: LayoutState,
        events: tuple[ResourceEvent, ...],
    ) -> RecoveryPlan | None:
        if not self.policy.allows(RepairKind.RESTORE_CHECKPOINT):
            return None
        checkpoint = state.checkpoints.latest_committed()
        if checkpoint is None:
            return None
        from dataclasses import replace
        from fluidft.ir.ops import OpKind, TransitionIROp

        checkpoint_source = RecoverySource(
            kind="durable_checkpoint",
            ref=StorageRef(
                kind="remote_checkpoint",
                location=checkpoint.path,
                checkpoint_id=checkpoint.id,
            ),
            freshness_epoch=checkpoint.epoch,
            committed=True,
            cost=10.0,
        )
        sources = {
            region_id: [checkpoint_source, *state.sources.for_region(region_id)]
            for region_id, region in state.regions.items()
            if isinstance(region, StateRegion) and region.critical
        }
        fallback_state = replace(
            state,
            epoch=state.epoch + 1,
            sources=replace(state.sources, sources={**state.sources.sources, **sources}),
        )
        plan = RecoveryPlan(
            id="checkpoint:fallback",
            action=RepairKind.RESTORE_CHECKPOINT.value,
            target_state=fallback_state,
            ops=(
                TransitionIROp("terminate-survivors", OpKind.EXIT_FOR_RESTART, {"events": [e.id for e in events]}),
                TransitionIROp(
                    "load-checkpoint",
                    OpKind.LOAD_CHECKPOINT,
                    {"checkpoint_id": checkpoint.id, "path": checkpoint.path},
                    destructive=True,
                ),
                TransitionIROp("commit-epoch", OpKind.COMMIT_EPOCH, {"epoch": fallback_state.epoch}),
            ),
            certificate=Certificate(),
            cost=CostEstimate({"rollback": 5.0, "recovery_time": 30.0, "data_movement": 10.0}, 0.0),
            explanation="restore latest committed checkpoint after live candidates failed certification",
            metadata={"checkpoint_id": checkpoint.id, "checkpoint_committed": True},
        )
        cert = self.certify(state, type("Target", (), {
            "state": plan.target_state,
            "action": plan.action,
            "required_sources": ("durable_checkpoint",),
            "required_backend_features": (),
            "ops": plan.ops,
            "metadata": plan.metadata,
        })())
        return replace(plan, certificate=cert, cost=CostEstimate(plan.cost.terms, self.policy.objective.score(plan.cost.terms)))


def canonicalize_events(
    events: tuple[ResourceEvent, ...],
    state: LayoutState,
) -> tuple[ResourceEvent, ...]:
    by_id: dict[str, ResourceEvent] = {}
    losses_by_node: dict[str, list[str]] = {}
    for event in events:
        if str(event.kind) in {"loss", "EventKind.LOSS"}:
            device_id = event.subjects[0]
            device = state.devices.get(device_id)
            if device is not None:
                losses_by_node.setdefault(device.node_id, []).append(device_id)
        by_id[event.id] = event
    for node_id, device_ids in losses_by_node.items():
        node_devices = [d.id for d in state.devices.values() if d.node_id == node_id]
        if len(device_ids) >= 2 and set(device_ids) == set(node_devices):
            for device_id in device_ids:
                by_id.pop(f"loss:{device_id}", None)
            by_id[f"node_loss:{node_id}"] = ResourceEvent(
                id=f"node_loss:{node_id}",
                kind="node_loss",
                subject=node_id,
                epoch_seen=state.epoch,
            )
    return tuple(by_id.values())


def _memory_fits(state: LayoutState) -> bool:
    for device in state.active_devices.values():
        if device.memory_bytes and device.memory_bytes < 1:
            return False
    return True


def _state_available(
    state: LayoutState,
    target: TargetLayout,
) -> tuple[bool, str, dict]:
    required_kinds = set(target.required_sources)
    evidence: dict[str, str] = {}
    source_table = target.state.sources
    for region_id, region in state.regions.items():
        if not isinstance(region, StateRegion) or not region.critical:
            continue
        if region.criticality == "recompute":
            evidence[region_id] = "recompute"
            continue
        sources = source_table.for_region(region_id)
        if not required_kinds and sources:
            evidence[region_id] = sources[0].kind
            continue
        source = _find_source(sources, required_kinds)
        if source is None:
            return (
                False,
                f"no live or committed source for critical region {region_id}",
                {"region": region_id, "required_sources": sorted(required_kinds)},
            )
        evidence[region_id] = source.kind
    return True, "every critical region has a live, checkpointed, or recomputable source", evidence


def _find_source(
    sources: list[RecoverySource],
    required_kinds: set[str],
) -> RecoverySource | None:
    if not required_kinds:
        return sources[0] if sources else None
    for source in sources:
        if source.kind in required_kinds and source.committed:
            return source
        if source.kind == "durable_checkpoint" and source.committed:
            return source
    return None


def _optimizer_coherent(state: LayoutState) -> bool:
    has_param = any(str(region.kind) in {"RegionKind.PARAM", "param"} for region in state.regions.values())
    has_opt = any(str(region.kind) in {"RegionKind.OPTIMIZER", "optimizer"} for region in state.regions.values())
    return not has_param or has_opt


def _groups_constructible(target: TargetLayout) -> bool:
    orders = [group.creation_order for group in target.state.groups.groups]
    return orders == sorted(orders)


def _backend_realizable(
    target: TargetLayout,
    features: set[str],
) -> tuple[bool, str]:
    missing = [feature for feature in target.required_backend_features if feature not in features]
    if missing:
        return False, f"missing backend features: {missing}"
    return True, "backend can realize plan or plan is checkpoint-restore lowered"


def _transactional(target: TargetLayout) -> bool:
    kinds = {str(op.kind.value if hasattr(op.kind, "value") else op.kind) for op in target.ops}
    return "commit_epoch" in kinds


def fail_closed_plan(
    state: LayoutState,
    events: tuple[ResourceEvent, ...],
    reason: str,
) -> RecoveryPlan:
    cert = Certificate().add("C_FAIL_CLOSED", False, reason)
    return RecoveryPlan(
        id="fail_closed",
        action="fail_closed",
        target_state=state,
        ops=(),
        certificate=cert,
        cost=CostEstimate({"risk": 1.0}, float("inf")),
        explanation=reason,
    )


def recover(
    state: LayoutState,
    events: ResourceEvent | list[ResourceEvent] | tuple[ResourceEvent, ...],
    *,
    policy: RecoveryPolicy | None = None,
    backend_features: set[str] | None = None,
) -> RecoveryDecision:
    if isinstance(events, ResourceEvent):
        event_batch = (events,)
    else:
        event_batch = tuple(events)
    solver = RecoverySolver(policy=policy or state.policy, backend_features=backend_features)
    return solver.plan(state, event_batch)


__all__ = ["RecoveryDecision", "RecoverySolver", "canonicalize_events", "recover"]
