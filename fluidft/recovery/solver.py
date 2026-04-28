"""Recovery-layout compiler algorithm."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from fluidft.backend.runtime import FrameworkCapabilities
from fluidft.compute.state import validate
from fluidft.recovery.certificate import RecoveryCertificate
from fluidft.recovery.ir import CostEstimate, MigrationPlan
from fluidft.recovery.policy import RecoveryPolicy
from fluidft.recovery.realization import LayoutCandidate, Realization, default_realizations
from fluidft.recovery.state import FaultBatch, FaultEvent, RuntimeState


@dataclass(frozen=True)
class RecoveryDecision:
    state: RuntimeState
    faults: FaultBatch
    candidates: tuple[LayoutCandidate, ...]
    selected: MigrationPlan | None
    certificate: RecoveryCertificate
    rejected: tuple[tuple[str, RecoveryCertificate], ...] = ()

    @property
    def ok(self) -> bool:
        return self.selected is not None and self.certificate.ok

    def require(self) -> MigrationPlan:
        if self.selected is None:
            self.certificate.require()
            raise RuntimeError("Fluid recovery solver did not select a plan")
        self.certificate.require()
        return self.selected

    def as_record(self) -> dict:
        return {
            "ok": self.ok,
            "faults": [
                {
                    "kind": event.kind,
                    "device_ids": list(event.device_ids),
                    "node_ids": list(event.node_ids),
                    "alpha": event.alpha,
                }
                for event in self.faults.events
            ],
            "selected": None if self.selected is None else self.selected.as_record(),
            "certificate": self.certificate.as_record(),
            "candidates": [candidate.id for candidate in self.candidates],
            "rejected": [
                {"candidate_id": candidate_id, "certificate": cert.as_record()}
                for candidate_id, cert in self.rejected
            ],
        }


@dataclass
class RecoverySolver:
    policy: RecoveryPolicy = field(default_factory=RecoveryPolicy)
    realizations: tuple[Realization, ...] = field(default_factory=default_realizations)
    capabilities: FrameworkCapabilities | None = None

    def recover(
        self,
        state: RuntimeState,
        faults: FaultBatch | FaultEvent | Iterable[FaultEvent],
        *,
        capabilities: FrameworkCapabilities | None = None,
    ) -> RecoveryDecision:
        fault_batch = self._canonicalize(faults)
        candidate_list = self._enumerate_candidates(state, fault_batch)
        accepted: list[tuple[float, LayoutCandidate, RecoveryCertificate]] = []
        rejected: list[tuple[str, RecoveryCertificate]] = []
        caps = capabilities if capabilities is not None else self.capabilities

        for candidate in candidate_list:
            cert = self._certify(state, fault_batch, candidate, caps)
            if cert.ok:
                score = self.policy.objective.score(candidate.cost_terms)
                accepted.append((score, candidate, cert))
            else:
                rejected.append((candidate.id, cert))

        if not accepted:
            cert = RecoveryCertificate().add(
                "candidate_exists",
                False,
                "no candidate satisfied policy, state availability, and backend constraints",
            )
            return RecoveryDecision(
                state=state,
                faults=fault_batch,
                candidates=tuple(candidate_list),
                selected=None,
                certificate=cert,
                rejected=tuple(rejected),
            )

        accepted.sort(key=lambda item: item[0])
        score, candidate, cert = accepted[0]
        plan = MigrationPlan(
            candidate_id=candidate.id,
            action=candidate.action,
            realization=candidate.realization,
            target_state=candidate.target_state,
            ops=candidate.plan_ops,
            cost=CostEstimate(terms=dict(candidate.cost_terms), score=score),
            rollback_boundary=state.boundary_id,
            lost_steps=int(candidate.cost_terms.get("rollback", 1.0)),
            metadata=dict(candidate.metadata),
        )
        return RecoveryDecision(
            state=state,
            faults=fault_batch,
            candidates=tuple(candidate_list),
            selected=plan,
            certificate=cert.add("selected_min_cost", True, f"score={score:.3f}"),
            rejected=tuple(rejected),
        )

    def _canonicalize(
        self, faults: FaultBatch | FaultEvent | Iterable[FaultEvent]
    ) -> FaultBatch:
        if isinstance(faults, FaultBatch):
            return faults
        if isinstance(faults, FaultEvent):
            return FaultBatch.of(faults)
        return FaultBatch.of(tuple(faults))

    def _enumerate_candidates(
        self,
        state: RuntimeState,
        faults: FaultBatch,
    ) -> list[LayoutCandidate]:
        candidates: list[LayoutCandidate] = []
        seen: set[str] = set()
        for realization in self.realizations:
            for candidate in realization.propose(state, faults, self.policy):
                if candidate.id in seen:
                    continue
                seen.add(candidate.id)
                candidates.append(candidate)
        return candidates

    def _certify(
        self,
        state: RuntimeState,
        faults: FaultBatch,
        candidate: LayoutCandidate,
        capabilities: FrameworkCapabilities | None,
    ) -> RecoveryCertificate:
        cert = RecoveryCertificate()
        validity = validate(candidate.target_state)
        cert = cert.add("structure_valid", validity.ok, validity.reason())
        cert = cert.add(
            "policy_allowed",
            self.policy.allows(candidate.action),
            f"action={candidate.action}",
        )
        cert = cert.add(
            "fault_batch_nonempty",
            bool(faults.events),
            "recovery requires at least one event",
        )
        cert = cert.add(
            "state_available",
            self._state_available(state, candidate),
            self._state_availability_detail(state, candidate),
        )
        cert = cert.add(
            "backend_supported",
            self._backend_supported(candidate, capabilities),
            self._backend_detail(candidate, capabilities),
        )
        cert = cert.add(
            "transactional_plan",
            self._transactional(candidate),
            "plan contains prepare/stage/commit phases or is checkpoint fallback",
        )
        return cert

    def _state_available(self, state: RuntimeState, candidate: LayoutCandidate) -> bool:
        required = set(candidate.required_sources)
        if not required:
            return True
        if not state.regions:
            return True
        for region in state.regions:
            if not region.critical:
                continue
            if region.has_source("live_device_memory"):
                continue
            if not region.has_source(*required):
                return False
        return True

    def _state_availability_detail(
        self, state: RuntimeState, candidate: LayoutCandidate
    ) -> str:
        if not candidate.required_sources:
            return "candidate does not require extra recovery sources"
        if not state.regions:
            return "no explicit critical regions registered; assuming backend owns live state"
        return f"required_sources={list(candidate.required_sources)}"

    def _backend_supported(
        self,
        candidate: LayoutCandidate,
        capabilities: FrameworkCapabilities | None,
    ) -> bool:
        if capabilities is None:
            return True
        for cap in candidate.required_capabilities:
            if not bool(getattr(capabilities, cap, False)):
                return False
        return True

    def _backend_detail(
        self,
        candidate: LayoutCandidate,
        capabilities: FrameworkCapabilities | None,
    ) -> str:
        if capabilities is None:
            return "offline compile mode; backend capabilities were not supplied"
        missing = [
            cap
            for cap in candidate.required_capabilities
            if not bool(getattr(capabilities, cap, False))
        ]
        if missing:
            return f"missing capabilities={missing} on backend={capabilities.name}"
        return f"backend={capabilities.name}"

    def _transactional(self, candidate: LayoutCandidate) -> bool:
        phases = {op.phase for op in candidate.plan_ops}
        if candidate.action == "restore_checkpoint":
            return True
        return bool({"prepare", "stage", "commit"} & phases) and "commit" in phases


def recover(
    state: RuntimeState,
    faults: FaultBatch | FaultEvent | Iterable[FaultEvent],
    *,
    policy: RecoveryPolicy | None = None,
    capabilities: FrameworkCapabilities | None = None,
    realizations: tuple[Realization, ...] | None = None,
) -> RecoveryDecision:
    solver = RecoverySolver(
        policy=policy or RecoveryPolicy(),
        realizations=realizations or default_realizations(),
        capabilities=capabilities,
    )
    return solver.recover(state, faults)


__all__ = ["RecoveryDecision", "RecoverySolver", "recover"]
