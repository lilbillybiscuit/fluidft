"""Small synchronous HTTP client for FluidFT's benchmark control plane."""

from __future__ import annotations

import os
import time
from typing import Any

import requests

from fluidft.backend.runtime import BoundaryPhase, LayoutPlan, RecoveryEvent
from fluidft.control.protocol import RecoveryProposal, jsonable as _jsonable


class ControlClient:
    """Client for the coordinator service.

    The client is intentionally tiny and dependency-light. It is used both by
    sidecars and by trainer code that wants to emit metrics or poll committed
    recovery events at boundaries.
    """

    def __init__(
        self,
        url: str | None = None,
        *,
        run_id: str | None = None,
        timeout: float = 2.0,
    ) -> None:
        self.url = (url or os.environ.get("FLUIDFT_CONTROL_URL") or "").rstrip("/")
        self.run_id = run_id or os.environ.get("FLUIDFT_RUN_ID") or "default"
        self.timeout = timeout

    @property
    def enabled(self) -> bool:
        return bool(self.url)

    def event(self, kind: str, **payload: Any) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        body = {
            "kind": kind,
            "timestamp": time.time(),
            **_jsonable(payload),
        }
        response = requests.post(
            f"{self.url}/runs/{self.run_id}/event",
            json=body,
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def register_rank(self, **payload: Any) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        response = requests.post(
            f"{self.url}/runs/{self.run_id}/register_rank",
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def heartbeat(self, **payload: Any) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        response = requests.post(
            f"{self.url}/runs/{self.run_id}/heartbeat",
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def events_after(self, seq: int) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        response = requests.get(
            f"{self.url}/runs/{self.run_id}/events",
            params={"after": seq},
            timeout=self.timeout,
        )
        response.raise_for_status()
        return list(response.json()["events"])

    def state(self) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        response = requests.get(
            f"{self.url}/runs/{self.run_id}/state",
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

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
        self, proposal: RecoveryProposal, *, rank: int | None = None
    ) -> dict[str, Any] | None:
        payload = _jsonable(proposal)
        if rank is not None:
            payload["rank"] = rank
        return self.event("recovery_proposal", **payload)

    def inject_kill(
        self,
        *,
        rank: int,
        signal_name: str = "SIGKILL",
    ) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        response = requests.post(
            f"{self.url}/runs/{self.run_id}/inject/kill",
            json={
                "rank": rank,
                "signal": signal_name,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()
