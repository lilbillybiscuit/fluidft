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
            propagation_index = _propagation_order_index(self.policy)
            accepted.sort(
                key=lambda p: (
                    p.cost.score,
                    propagation_index(p.metadata.get("scope")),
                )
            )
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
        layout_ok, layout_reason, layout_evidence = _layout_valid(state, target)
        cert = cert.add("C_LAYOUT_VALID", layout_ok, layout_reason, **layout_evidence)
        memory_ok, memory_reason, memory_evidence = _memory_fits(target.state)
        cert = cert.add("C_MEMORY", memory_ok, memory_reason, **memory_evidence)
        state_ok, state_reason, state_evidence = _state_available(state, target)
        cert = cert.add("C_STATE_AVAILABLE", state_ok, state_reason, **state_evidence)
        shard_ok, shard_reason, shard_evidence = _shard_transfer_available(target)
        cert = cert.add("C_SHARD_TRANSFER_SOURCE", shard_ok, shard_reason, **shard_evidence)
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
        tx_ok, tx_reason = _transactional(target)
        cert = cert.add(
            "C_TRANSACTIONAL",
            tx_ok,
            tx_reason or "plan contains commit op and destructive ops are staged or restart-based",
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
        deadline_ms = target.metadata.get("preempt_deadline_ms") if hasattr(target, "metadata") else None
        if deadline_ms is not None:
            recovery_lower = float(
                target.cost_terms.get("recovery_time_ms_lower")
                or target.cost_terms.get("recovery_time", 0.0) * 1000.0
                or 0.0
            )
            cert = cert.add(
                "C_PREEMPT_DEADLINE",
                recovery_lower <= float(deadline_ms),
                "candidate recovery lower-bound time must fit within the preempt deadline",
                deadline_ms=float(deadline_ms),
                recovery_lower_ms=recovery_lower,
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


def _propagation_order_index(policy: RecoveryPolicy):
    """Build a tie-break key over candidate ``metadata["scope"]`` values.

    The policy carries ``propagation.order`` (default ``(LOCAL, SCOPED, COHORT)``).
    When two candidates score equally on the cost model, prefer the one
    whose scope appears earlier in the policy's ordering. Candidates with
    no scope metadata sort after all explicit choices.
    """

    try:
        order = list(policy.propagation.order)
    except Exception:
        order = []
    rank: dict[str, int] = {}
    for i, mode in enumerate(order):
        value = mode.value if hasattr(mode, "value") else str(mode)
        rank[str(value).lower()] = i

    def key(scope) -> int:
        if scope is None:
            return len(rank) + 1
        if hasattr(scope, "value"):
            scope = scope.value
        return rank.get(str(scope).lower(), len(rank))

    return key


def _now_seconds() -> float:
    import time

    return time.time()


def _canonicalize_preempt(event: ResourceEvent, now_s: float) -> ResourceEvent:
    """Rewrite an elapsed preempt to a loss; stamp future ones with effective deadline.

    A preempt event carries ``deadline_ms`` (the wall-clock window the
    scheduler has left the rank) and ``observed_at`` (when the event
    was created). If ``observed_at + deadline_ms/1000 <= now_s``, the
    preempt has already elapsed and is rewritten to a ``loss`` event
    so the regular failure path runs. Otherwise, ``effective_deadline_ms``
    is stamped into the payload (relative to ``now_s``) so realizations
    can prefer reshapes that finish in time.
    """

    payload = dict(event.payload)
    deadline_ms = float(payload.get("deadline_ms", 0.0))
    observed_at = float(payload.get("observed_at", event.observed_at or now_s))
    deadline_at_s = observed_at + deadline_ms / 1000.0
    remaining_s = deadline_at_s - now_s
    if remaining_s <= 0.0:
        # Elapsed; rewrite as a loss event of the same subject.
        subject = event.subjects[0] if event.subjects else event.subject
        return ResourceEvent(
            id=f"loss:{subject}",
            kind="loss",
            subject=event.subject,
            observed_at=event.observed_at,
            epoch_seen=event.epoch_seen,
            payload={
                **{k: v for k, v in payload.items() if k not in ("deadline_ms",)},
                "preempt_elapsed": True,
            },
        )
    payload["effective_deadline_ms"] = max(0.0, remaining_s * 1000.0)
    payload["deadline_at_s"] = deadline_at_s
    from dataclasses import replace as _replace

    return _replace(event, payload=payload)


def canonicalize_events(
    events: tuple[ResourceEvent, ...],
    state: LayoutState,
    *,
    now: float | None = None,
) -> tuple[ResourceEvent, ...]:
    by_id: dict[str, ResourceEvent] = {}
    losses_by_node: dict[str, list[str]] = {}
    degrades_by_subject: dict[str, list[ResourceEvent]] = {}
    now_s = _now_seconds() if now is None else float(now)
    for event in events:
        kind_str = str(event.kind)
        if kind_str in {"preempt", "EventKind.PREEMPT"}:
            event = _canonicalize_preempt(event, now_s)
            kind_str = str(event.kind)
        if kind_str in {"loss", "EventKind.LOSS"}:
            device_id = event.subjects[0]
            device = state.devices.get(device_id)
            if device is not None:
                losses_by_node.setdefault(device.node_id, []).append(device_id)
        if kind_str in {"degrade", "EventKind.DEGRADE"}:
            subject = event.subjects[0] if event.subjects else ""
            degrades_by_subject.setdefault(subject, []).append(event)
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
    for subject, observations in degrades_by_subject.items():
        if len(observations) <= 1:
            continue
        alphas = sorted(float(e.payload.get("alpha", 1.0)) for e in observations)
        mid = len(alphas) // 2
        median = alphas[mid] if len(alphas) % 2 == 1 else (alphas[mid - 1] + alphas[mid]) / 2
        for observation in observations:
            by_id.pop(observation.id, None)
        merged_id = f"degrade:{subject}:merged"
        by_id[merged_id] = ResourceEvent(
            id=merged_id,
            kind="degrade",
            subject=subject,
            epoch_seen=state.epoch,
            payload={
                "alpha": median,
                "merged_from": [e.id for e in observations],
                "samples": len(observations),
            },
        )
    return tuple(by_id.values())


_MEMORY_SAFETY_FACTOR = 0.9
_ACTIVATION_RESERVE_FRAC = 0.2


def _memory_fits(state: LayoutState) -> tuple[bool, str, dict]:
    """Estimate per-device byte usage and compare against device memory.

    Per design §11.3:  params + optimizer + buffers + peak_activations
                       ≤ memory * 0.9

    The estimator works in three modes, in priority order:

    1. If ``state.shard_maps`` is populated, sum each shard's byte estimate
       on the rank that owns it.
    2. Else, if any region has a shape, assume params replicate or shard
       evenly across active ranks and divide accordingly.
    3. Otherwise return True (we have no basis to judge).

    Devices with ``memory_bytes == 0`` are treated as mock/test devices
    with unbounded memory and skipped.
    """
    devices = {device_id: device for device_id, device in state.active_devices.items() if device.memory_bytes}
    if not devices:
        return True, "no devices report a memory budget; check skipped", {}

    rank_bytes: dict[int, int] = {}
    used_estimator = "none"

    if state.shard_maps:
        used_estimator = "shard_maps"
        for shard_map in state.shard_maps.values():
            for shard in getattr(shard_map, "shards", ()):  # ShardIdentity
                size = int(getattr(shard, "byte_size_estimate", 0) or 0)
                if size <= 0:
                    continue
                for rank in getattr(shard, "owner_ranks", ()) or ():
                    rank_bytes[int(rank)] = rank_bytes.get(int(rank), 0) + size

    if not rank_bytes:
        regions_with_shape = [
            region for region in state.regions.values()
            if getattr(region, "shape", None)
        ]
        if regions_with_shape:
            used_estimator = "even_partition"
            n_ranks = max(1, len(devices))
            from functools import reduce
            from operator import mul
            param_bytes = 0
            opt_bytes = 0
            for region in regions_with_shape:
                shape = region.shape or ()
                numel = reduce(mul, shape, 1) if shape else 0
                bytes_per_elem = _approx_dtype_bytes(getattr(region, "dtype", None))
                size = numel * bytes_per_elem
                kind_str = str(region.kind).lower()
                if "optimizer" in kind_str:
                    opt_bytes += size
                elif "param" in kind_str:
                    param_bytes += size
            if param_bytes == 0 and opt_bytes == 0:
                return True, "regions have shape but zero estimated bytes", {}
            if opt_bytes == 0 and param_bytes > 0:
                opt_bytes = 2 * param_bytes  # AdamW exp_avg + exp_avg_sq
            per_rank = (param_bytes + opt_bytes) // n_ranks
            for device in devices.values():
                rank = device.global_rank if device.global_rank is not None else 0
                rank_bytes[int(rank)] = rank_bytes.get(int(rank), 0) + per_rank

    if not rank_bytes:
        return True, "no region/shard byte estimates available; check skipped", {}

    overflow = []
    evidence: dict = {"estimator": used_estimator}
    for device in devices.values():
        if device.global_rank is None:
            continue
        rank = int(device.global_rank)
        used = rank_bytes.get(rank, 0)
        used_with_act = int(used * (1.0 + _ACTIVATION_RESERVE_FRAC))
        budget = int(device.memory_bytes * _MEMORY_SAFETY_FACTOR)
        if used_with_act > budget:
            overflow.append({
                "device": device.id,
                "rank": rank,
                "used_bytes": used_with_act,
                "budget_bytes": budget,
            })
    if overflow:
        return False, f"{len(overflow)} device(s) over memory budget", {"estimator": used_estimator, "overflow": overflow}
    return True, "estimated per-rank state fits device memory", evidence


def _approx_dtype_bytes(dtype) -> int:
    if not dtype:
        return 4
    value = str(dtype).lower()
    if any(token in value for token in ("float64", "double", "int64", "long")):
        return 8
    if any(token in value for token in ("float16", "bfloat16", "half", "int16", "short")):
        return 2
    if any(token in value for token in ("int8", "uint8", "bool")):
        return 1
    return 4


def _layout_valid(
    state: LayoutState,
    target: TargetLayout,
) -> tuple[bool, str, dict]:
    """Real geometric/structural validation, replacing the prior hardcoded True.

    Skipped for RESTORE_CHECKPOINT plans, where the checkpoint loader rebuilds
    a coherent layout from durable state.
    """
    if target.action == RepairKind.RESTORE_CHECKPOINT.value:
        return True, "checkpoint restore rebuilds layout from durable state", {}

    target_state = target.state
    organization = target_state.organization
    evidence: dict = {}

    # 1. Mesh geometry: for rectangular meshes, product(shape) must equal device count.
    if str(getattr(organization, "kind", "rectangular_mesh")) == "rectangular_mesh":
        for mesh_name, mesh in organization.meshes.items():
            shape = tuple(mesh.shape)
            expected = 1
            for size in shape:
                expected *= int(size)
            actual = len(mesh.device_ids)
            if expected != actual:
                return (
                    False,
                    f"mesh '{mesh_name}' shape {shape} requires {expected} devices "
                    f"but has {actual}",
                    {"mesh": mesh_name, "shape": list(shape), "device_count": actual},
                )
            evidence[f"mesh:{mesh_name}"] = f"{shape}={expected} devices"

    # 2. Replica integrity: tp_degree matches rank count; no duplicate ranks.
    seen_ranks: set[int] = set()
    for replica in organization.replicas.values():
        if len(replica.ranks) != int(replica.tp_degree):
            return (
                False,
                f"replica {replica.replica_id} has tp_degree={replica.tp_degree} "
                f"but {len(replica.ranks)} ranks {list(replica.ranks)}",
                {"replica": replica.replica_id, "tp_degree": replica.tp_degree, "ranks": list(replica.ranks)},
            )
        ranks_set = set(int(r) for r in replica.ranks)
        if len(ranks_set) != len(replica.ranks):
            return (
                False,
                f"replica {replica.replica_id} has duplicate ranks {list(replica.ranks)}",
                {"replica": replica.replica_id, "ranks": list(replica.ranks)},
            )
        overlap = seen_ranks & ranks_set
        if overlap:
            return (
                False,
                f"rank(s) {sorted(overlap)} appear in multiple replicas",
                {"replica": replica.replica_id, "overlap": sorted(overlap)},
            )
        seen_ranks |= ranks_set
    if organization.replicas:
        evidence["replicas"] = sorted(organization.replicas)

    # 3. Axis sizes positive (caught geometrically above too, but explicit).
    for mesh in organization.meshes.values():
        for axis in mesh.axes:
            if int(axis.size) < 1:
                return (
                    False,
                    f"axis '{axis.name}' has non-positive size {axis.size}",
                    {"axis": axis.name, "size": axis.size},
                )

    return True, "mesh geometry, replica integrity, and axis sizes are coherent", evidence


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


def _shard_transfer_available(target: TargetLayout) -> tuple[bool, str, dict]:
    plan = target.metadata.get("transfer_plan")
    if not isinstance(plan, dict):
        return True, "no shard-transfer plan required", {}
    fallback_required = bool(plan.get("fallback_required", False))
    modes = list(plan.get("modes", []))
    if fallback_required:
        checkpoint = target.state.checkpoints.latest_committed()
        if checkpoint is None:
            return (
                False,
                "live shard transfer cannot cover every target shard and no committed checkpoint exists",
                {"modes": modes},
            )
        return True, "missing live shards can fall back to a committed checkpoint", {"modes": modes, "checkpoint_id": checkpoint.id}
    return True, "every target shard has a live source owner", {"modes": modes}


def _optimizer_coherent(state: LayoutState) -> bool:
    """For every PARAM region with a fqn, at least one OPTIMIZER region must
    reference that fqn (substring match) and have a compatible shape when both
    are populated. Falls back to a presence-only check when fqns are absent.
    """
    params: list = []
    opts: list = []
    for region in state.regions.values():
        kind_str = str(region.kind).lower()
        if "optimizer" in kind_str:
            opts.append(region)
        elif "param" in kind_str:
            params.append(region)
    if not params:
        return True
    if not opts:
        return False
    for param in params:
        if param.fqn is None:
            continue
        matched = [opt for opt in opts if opt.fqn and param.fqn in opt.fqn]
        if not matched:
            return False
        if param.shape is not None:
            shaped_opts = [opt for opt in matched if opt.shape is not None]
            if shaped_opts and not any(opt.shape == param.shape for opt in shaped_opts):
                return False
    return True


def _groups_constructible(target: TargetLayout) -> bool:
    orders = [group.creation_order for group in target.state.groups.groups]
    if orders != sorted(orders):
        return False
    known_ranks = {
        int(device.global_rank)
        for device in target.state.active_devices.values()
        if device.global_rank is not None
    }
    if not known_ranks:
        known_ranks = {int(device_id) for device_id in target.state.active_devices if str(device_id).isdigit()}
    for group in target.state.groups.groups:
        members = tuple(int(rank) for rank in group.members)
        if len(set(members)) != len(members):
            return False
        if known_ranks and not set(members) <= known_ranks:
            return False
    return True


def _backend_realizable(
    target: TargetLayout,
    features: set[str],
) -> tuple[bool, str]:
    missing = [feature for feature in target.required_backend_features if feature not in features]
    if missing:
        return False, f"missing backend features: {missing}"
    return True, "backend can realize plan or plan is checkpoint-restore lowered"


_STAGING_OP_KINDS = {
    "quiesce",
    "lease_devices",
    "lease_spare",
    "copy_region",
    "copy_shard_from_peer",
    "wait_checkpoint_commit",
    "build_device_mesh",
    "build_per_replica_tp_group",
    "rebuild_local_modules",
}
_RESTART_OP_KINDS = {"load_checkpoint", "exit_for_restart"}

# Per-OpKind inverse table. For each destructive forward kind, the
# compensating_op.kind must be one of these. Empty set ⇒ no semantic inverse
# exists (best-effort compensation; the plan must rely on staging instead).
_INVERSE_OP_KINDS: dict[str, set[str]] = {
    "lease_devices": {"hold_spare"},
    "hold_spare": {"lease_devices", "mark_failed"},
    "admit_unit": {"hold_spare"},
    "rebuild_group": {"rebuild_group"},
    "rebind_region": {"rebind_region"},
    "migrate_pp_layers": {"migrate_pp_layers"},
    "reshard_dtensor": {"reshard_dtensor"},
    "mark_failed": {"mark_degraded", "mark_failed"},
    "mark_degraded": {"mark_degraded", "mark_failed"},
    "rebuild_local_modules": {"rebuild_local_modules"},
    "build_device_mesh": {"build_device_mesh"},
}


def _op_kind_str(op) -> str:
    kind = op.kind
    return str(kind.value if hasattr(kind, "value") else kind).lower()


def _compensating_op_valid(op) -> tuple[bool, str | None]:
    """Verify ``op.compensating_op`` is a structurally plausible inverse of
    ``op``. This is the §13 invariant the prior version only spot-checked
    via ``compensating_op is not None``.

    Checks:
      1. ``compensating_op.kind`` is in the allowed inverse set for ``op.kind``.
      2. For round-trip ops (migrate_pp_layers, reshard_dtensor, rebind_region),
         the inverse's inputs round-trip the forward inputs.
      3. For symmetric ops (lease_devices ↔ hold_spare), the device set on
         the inverse must overlap the forward op's device set."""
    comp = getattr(op, "compensating_op", None)
    if comp is None:
        return True, None  # absence is handled separately by _transactional
    fwd_kind = _op_kind_str(op)
    inv_kind = _op_kind_str(comp)
    allowed = _INVERSE_OP_KINDS.get(fwd_kind)
    if allowed is None:
        return True, None  # op kind has no registered inverse contract
    if inv_kind not in allowed:
        return False, f"{fwd_kind}.compensating_op.kind={inv_kind} not in {sorted(allowed)}"
    fwd_in = dict(getattr(op, "inputs", {}) or {})
    inv_in = dict(getattr(comp, "inputs", {}) or {})
    if fwd_kind == "migrate_pp_layers":
        if "old_assignment" not in fwd_in:
            return False, "migrate_pp_layers: forward op missing old_assignment for round-trip"
        if list(inv_in.get("new_assignment", ())) != list(fwd_in["old_assignment"]):
            return False, "migrate_pp_layers: inverse new_assignment must equal forward old_assignment"
    if fwd_kind == "rebind_region":
        # remove ↔ add round-trip (either direction)
        fwd_remove = set(map(str, fwd_in.get("remove_owners") or ()))
        fwd_add = set(map(str, fwd_in.get("add_owners") or ()))
        inv_remove = set(map(str, inv_in.get("remove_owners") or ()))
        inv_add = set(map(str, inv_in.get("add_owners") or ()))
        if fwd_remove and not (fwd_remove <= inv_add):
            return False, "rebind_region: inverse must add back what forward removed"
        if fwd_add and not (fwd_add <= inv_remove):
            return False, "rebind_region: inverse must remove what forward added"
    if fwd_kind in {"lease_devices", "hold_spare", "admit_unit"}:
        fwd_devs = _coerce_devs(fwd_in)
        inv_devs = _coerce_devs(inv_in)
        if fwd_devs and not (fwd_devs & inv_devs):
            return False, f"{fwd_kind}: inverse device set disjoint from forward"
    return True, None


def _coerce_devs(inputs: dict) -> set[str]:
    for key in ("device_ids", "devices", "subjects", "members", "spare_ranks"):
        v = inputs.get(key)
        if v:
            return {str(x) for x in v}
    single = inputs.get("device_id")
    return {str(single)} if single is not None else set()


def _transactional(target: TargetLayout) -> tuple[bool, str | None]:
    """Plan must end in commit_epoch, and every destructive op must either be
    restart-based, carry a *valid* compensating_op (kind + inputs round-trip),
    or be preceded by a staging op (quiesce/lease/copy/wait). This enforces
    design §13's "no destructive migration before commit unless inverse log
    or shadow copy exists" rule. Returns (ok, reason)."""
    ops = list(target.ops)
    if not ops:
        return False, "empty op list"
    kinds_in_order = [_op_kind_str(op) for op in ops]
    if kinds_in_order[-1] != "commit_epoch":
        return False, f"last op is {kinds_in_order[-1]}, not commit_epoch"
    for i, op in enumerate(ops):
        if not getattr(op, "destructive", False):
            continue
        kind_str = kinds_in_order[i]
        if kind_str in _RESTART_OP_KINDS:
            continue
        if getattr(op, "compensating_op", None) is not None:
            ok, reason = _compensating_op_valid(op)
            if ok:
                continue
            # Fall through to staging precondition check; if that also fails,
            # surface the compensating-op reason as the diagnostic.
            prior_kinds = set(kinds_in_order[:i])
            if prior_kinds & _STAGING_OP_KINDS:
                continue
            return False, f"op {i} ({kind_str}) compensating_op invalid: {reason}"
        prior_kinds = set(kinds_in_order[:i])
        if prior_kinds & _STAGING_OP_KINDS:
            continue
        return False, f"destructive op {i} ({kind_str}) has no staging or compensating_op"
    return True, None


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
