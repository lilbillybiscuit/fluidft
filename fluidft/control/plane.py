"""Transport-neutral control-plane facade."""

from __future__ import annotations

from typing import Any, Iterable, Protocol

from fluidft.backend.runtime import BoundaryPhase, LayoutPlan, RecoveryEvent
from fluidft.control.protocol import RecoveryProposal, jsonable as _jsonable


class ControlPlane(Protocol):
    """Logical trainer-facing control plane.

    Implementations may talk to the legacy HTTP coordinator, a local rank agent,
    or a test double. Callers should not depend on the underlying transport.
    """

    @property
    def enabled(self) -> bool: ...

    def event(self, kind: str, **payload: Any) -> dict[str, Any] | None: ...

    def register_rank(self, **payload: Any) -> dict[str, Any] | None: ...

    def heartbeat(self, **payload: Any) -> dict[str, Any] | None: ...

    def events_after(self, seq: int) -> list[dict[str, Any]]: ...

    def stream_events(self, after_seq: int = 0) -> Iterable[dict[str, Any]]: ...

    def stream_commands(
        self,
        rank: int | None = None,
        after_seq: int = 0,
    ) -> Iterable[dict[str, Any]]: ...

    def ack_command(
        self,
        command_id: str | None = None,
        **payload: Any,
    ) -> dict[str, Any] | None: ...

    def submit_plan(self, **payload: Any) -> dict[str, Any] | None: ...

    def ack_plan(self, plan_id: str, *, action: str, **payload: Any) -> dict[str, Any] | None: ...

    def membership(self) -> dict[str, Any] | None: ...

    def state(self) -> dict[str, Any] | None: ...


class NoopControlPlane:
    """Disabled control-plane implementation for tests and local runs."""

    @property
    def enabled(self) -> bool:
        return False

    def event(self, kind: str, **payload: Any) -> dict[str, Any] | None:
        return None

    def register_rank(self, **payload: Any) -> dict[str, Any] | None:
        return None

    def heartbeat(self, **payload: Any) -> dict[str, Any] | None:
        return None

    def events_after(self, seq: int) -> list[dict[str, Any]]:
        return []

    def stream_events(self, after_seq: int = 0) -> Iterable[dict[str, Any]]:
        return iter(())

    def stream_commands(
        self,
        rank: int | None = None,
        after_seq: int = 0,
    ) -> Iterable[dict[str, Any]]:
        return iter(())

    def ack_command(
        self,
        command_id: str | None = None,
        **payload: Any,
    ) -> dict[str, Any] | None:
        return None

    def submit_plan(self, **payload: Any) -> dict[str, Any] | None:
        return None

    def ack_plan(self, plan_id: str, *, action: str, **payload: Any) -> dict[str, Any] | None:
        return None

    def membership(self) -> dict[str, Any] | None:
        return None

    def state(self) -> dict[str, Any] | None:
        return None


class ControlPlaneMixin:
    """Convenience methods shared by concrete control-plane clients."""

    def boundary_phase(
        self,
        *,
        rank: int,
        phase: BoundaryPhase | str,
        boundary_id: str,
        framework: str | None = None,
        step: int | None = None,
    ) -> dict[str, Any] | None:
        return self.event(
            "boundary_phase",
            rank=rank,
            phase=phase,
            boundary_id=boundary_id,
            framework=framework,
            step=step,
        )

    def recovery_event(
        self,
        event: RecoveryEvent,
        *,
        rank: int | None = None,
    ) -> dict[str, Any] | None:
        payload = _jsonable(event)
        if "kind" in payload:
            payload["event_kind"] = payload.pop("kind")
        if rank is not None:
            payload["rank"] = rank
        return self.event("recovery_event", **payload)

    def layout_plan(self, plan: LayoutPlan, *, rank: int = 0) -> dict[str, Any] | None:
        return self.event("layout_plan", rank=rank, plan=plan)

    def recovery_proposal(
        self,
        proposal: RecoveryProposal,
        *,
        rank: int | None = None,
    ) -> dict[str, Any] | None:
        payload = _jsonable(proposal)
        if rank is not None:
            payload["rank"] = rank
        return self.event("recovery_proposal", **payload)

    def submit_plan(self, **payload: Any) -> dict[str, Any] | None:
        return self.event("plan_submitted", **_jsonable(payload))

    def ack_plan(self, plan_id: str, *, action: str, **payload: Any) -> dict[str, Any] | None:
        return self.event(
            "plan_ack",
            plan_id=plan_id,
            action=action,
            **_jsonable(payload),
        )


__all__ = ["ControlPlane", "ControlPlaneMixin", "NoopControlPlane"]
