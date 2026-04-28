"""IP-accessible FluidFT benchmark coordinator."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aiohttp import web

from fluidft.backend.runtime import BoundaryPhase
from fluidft.control.protocol import ControlEventKind, FaultIntent, event_record


SAFE_FAULT_PHASES = {
    BoundaryPhase.READY.value,
}


@dataclass
class RunState:
    events: list[dict[str, Any]] = field(default_factory=list)
    ranks: dict[str, dict[str, Any]] = field(default_factory=dict)
    membership_epoch: int = 0
    pending_failures: dict[str, dict[str, Any]] = field(default_factory=dict)
    committed_transition_ids: set[str] = field(default_factory=set)


class Coordinator:
    def __init__(self, *, export_jsonl: Path | None = None) -> None:
        self._runs: dict[str, RunState] = {}
        self._next_seq = 1
        self._lock = asyncio.Lock()
        self.export_jsonl = export_jsonl
        if export_jsonl is not None:
            export_jsonl.parent.mkdir(parents=True, exist_ok=True)

    def app(self) -> web.Application:
        app = web.Application()
        app.add_routes(
            [
                web.get("/healthz", self.healthz),
                web.post("/runs/{run_id}/register_rank", self.register_rank),
                web.post("/runs/{run_id}/heartbeat", self.heartbeat),
                web.post("/runs/{run_id}/event", self.event),
                web.get("/runs/{run_id}/events", self.events),
                web.get("/runs/{run_id}/state", self.state),
                web.post("/runs/{run_id}/inject/kill", self.inject_kill),
            ]
        )
        return app

    def _run(self, run_id: str) -> RunState:
        return self._runs.setdefault(run_id, RunState())

    async def _append(self, run_id: str, event: dict[str, Any]) -> dict[str, Any]:
        async with self._lock:
            state = self._run(run_id)
            record = {
                "seq": self._next_seq,
                "run_id": run_id,
                "timestamp": event.get("timestamp", time.time()),
                **event,
            }
            self._next_seq += 1
            state.events.append(record)
            if self.export_jsonl is not None:
                try:
                    with self.export_jsonl.open("a") as f:
                        f.write(json.dumps(record, sort_keys=True) + "\n")
                except OSError:
                    # Export logs are diagnostic. The coordinator must remain
                    # available even if a shared filesystem quota is exhausted.
                    pass
            return record

    async def healthz(self, _request: web.Request) -> web.Response:
        return web.json_response({"ok": True})

    async def register_rank(self, request: web.Request) -> web.Response:
        run_id = request.match_info["run_id"]
        body = await request.json()
        rank = str(body["rank"])
        async with self._lock:
            self._run(run_id).ranks[rank] = body
        record = await self._append(run_id, {"kind": "rank_registered", **body})
        return web.json_response(record)

    async def heartbeat(self, request: web.Request) -> web.Response:
        run_id = request.match_info["run_id"]
        body = await request.json()
        rank = str(body["rank"])
        async with self._lock:
            current = self._run(run_id).ranks.setdefault(rank, {})
            current.update(body)
            current["last_heartbeat"] = time.time()
        record = await self._append(run_id, {"kind": "heartbeat", **body})
        return web.json_response(record)

    async def event(self, request: web.Request) -> web.Response:
        run_id = request.match_info["run_id"]
        body = await request.json()
        if body.get("kind") == "trainer_ready":
            rank = str(body["rank"])
            async with self._lock:
                current = self._run(run_id).ranks.setdefault(rank, {})
                current.update(
                    {
                        "rank": int(rank),
                        "framework": body.get("framework"),
                        "trainer_ready": True,
                        "trainer_ready_at": time.time(),
                    }
                )
        if body.get("kind") == "boundary_phase":
            rank = str(body["rank"])
            phase = str(body["phase"])
            async with self._lock:
                state = self._run(run_id)
                current = state.ranks.setdefault(rank, {})
                current.update(
                    {
                        "rank": int(rank),
                        "phase": phase,
                        "boundary_id": body.get("boundary_id"),
                        "framework": body.get("framework"),
                        "step": body.get("step"),
                        "safe_to_fault": phase in SAFE_FAULT_PHASES,
                        "last_phase_update": time.time(),
                    }
                )

        record = await self._append(run_id, body)
        derived = []
        if body.get("kind") in {"trainer_killed", "trainer_failed"}:
            derived = await self._observe_trainer_failure(run_id, body)
        if body.get("kind") == ControlEventKind.RECOVERY_PROPOSAL.value:
            derived = [await self._commit_recovery_proposal(run_id, body)]
        response = dict(record)
        if derived:
            response["derived_events"] = derived
        return web.json_response(response)

    async def events(self, request: web.Request) -> web.Response:
        run_id = request.match_info["run_id"]
        after = int(request.query.get("after", "0"))
        async with self._lock:
            events = [e for e in self._run(run_id).events if int(e["seq"]) > after]
        return web.json_response({"events": events})

    async def state(self, request: web.Request) -> web.Response:
        run_id = request.match_info["run_id"]
        async with self._lock:
            state = self._run(run_id)
            payload = {
                "ranks": state.ranks,
                "membership_epoch": state.membership_epoch,
                "pending_failures": state.pending_failures,
                "event_count": len(state.events),
                "last_seq": state.events[-1]["seq"] if state.events else 0,
            }
        return web.json_response(payload)

    async def inject_kill(self, request: web.Request) -> web.Response:
        run_id = request.match_info["run_id"]
        body = await request.json()
        rank = int(body["rank"])
        signal_name = body.get("signal", "SIGKILL")
        fault_intent = await self._append(
            run_id,
            event_record(
                ControlEventKind.FAULT_INTENT,
                **FaultIntent(rank=rank, signal=signal_name, payload=body).__dict__,
            ),
        )

        fault = await self._append(
            run_id,
            {
                "kind": ControlEventKind.FAULT_INJECTED.value,
                "rank": rank,
                "signal": signal_name,
                "lease_id": None,
                "payload": body,
            },
        )
        command = await self._append(
            run_id,
            {
                "kind": ControlEventKind.SIDECAR_COMMAND.value,
                "rank": rank,
                "command": "kill",
                "signal": signal_name,
                "lease_id": None,
            },
        )
        async with self._lock:
            state = self._run(run_id)
            state.pending_failures[str(rank)] = {
                "rank": rank,
                "lease_id": None,
                "pre_membership_epoch": state.membership_epoch,
                "signal": signal_name,
                "payload": body,
            }
        return web.json_response(
            {
                "intent": fault_intent,
                "fault": fault,
                "command": command,
                "pending_failure": True,
            }
        )

    async def _observe_trainer_failure(
        self, run_id: str, body: dict[str, Any]
    ) -> list[dict[str, Any]]:
        rank = int(body["rank"])
        async with self._lock:
            state = self._run(run_id)
            pending = state.pending_failures.get(str(rank))
            if pending is None:
                pending = {
                    "rank": rank,
                    "lease_id": body.get("lease_id"),
                    "pre_membership_epoch": state.membership_epoch,
                    "signal": body.get("signal"),
                    "payload": body,
                }
                state.pending_failures[str(rank)] = pending
            old_epoch = state.membership_epoch
            rank_state = state.ranks.setdefault(str(rank), {})
            rank_state["trainer_ready"] = False
            rank_state["alive"] = False
            rank_state["failed_at"] = time.time()
            failure_id = pending.get("failure_id") or f"failure-{self._next_seq}"
            pending["failure_id"] = failure_id
            survivor_ranks = sorted(
                int(r)
                for r, rank_state in state.ranks.items()
                if int(r) != rank
                and rank_state.get("trainer_ready")
                and rank_state.get("alive", True)
            )
            abort_ranks = sorted(int(r) for r in state.ranks)

        observed = await self._append(
            run_id,
            {
                "kind": ControlEventKind.FAILURE_OBSERVED.value,
                "rank": rank,
                "failed_rank": rank,
                "failure_id": failure_id,
                "signal": pending.get("signal"),
                "lease_id": pending.get("lease_id"),
                "pre_membership_epoch": old_epoch,
                "payload": {"source": body.get("kind", "trainer_failed")},
            },
        )
        requested = await self._append(
            run_id,
            {
                "kind": ControlEventKind.RECOVERY_REQUESTED.value,
                "rank": rank,
                "failed_rank": rank,
                "failure_id": failure_id,
                "lease_id": pending.get("lease_id"),
                "pre_membership_epoch": old_epoch,
                "survivor_ranks": survivor_ranks,
                "payload": {"source": body.get("kind", "trainer_failed")},
            },
        )
        derived = [observed, requested]
        if not survivor_ranks:
            aborted = await self._append(
                run_id,
                {
                    "kind": ControlEventKind.RUN_ABORTED.value,
                    "rank": rank,
                    "failed_rank": rank,
                    "failure_id": failure_id,
                    "reason": "no_recoverable_survivors",
                    "pre_membership_epoch": old_epoch,
                    "abort_ranks": abort_ranks,
                    "payload": {"source": body.get("kind", "trainer_failed")},
                },
            )
            derived.append(aborted)
            for abort_rank in abort_ranks:
                derived.append(
                    await self._append(
                        run_id,
                        {
                            "kind": ControlEventKind.SIDECAR_COMMAND.value,
                            "rank": abort_rank,
                            "command": "abort",
                            "signal": "SIGTERM",
                            "failure_id": failure_id,
                            "reason": "no_recoverable_survivors",
                        },
                    )
                )
        return derived

    async def _commit_recovery_proposal(
        self, run_id: str, proposal: dict[str, Any]
    ) -> dict[str, Any]:
        failed_rank = int(proposal.get("failed_rank", proposal.get("rank")))
        proposer_rank = int(proposal.get("proposer_rank", proposal.get("rank", -1)))
        pre_epoch = int(proposal.get("pre_membership_epoch", -1))
        transition = str(proposal.get("transition") or "")
        requested_transition_id = proposal.get("transition_id")
        rejected = None
        committed = None
        async with self._lock:
            state = self._run(run_id)
            pending = state.pending_failures.get(str(failed_rank))
            current_epoch = state.membership_epoch
            transition_id = requested_transition_id or f"transition-{current_epoch + 1}"
            if transition_id in state.committed_transition_ids:
                rejected = {
                    "kind": ControlEventKind.RECOVERY_PROPOSAL_REJECTED.value,
                    "rank": proposer_rank,
                    "failed_rank": failed_rank,
                    "transition_id": transition_id,
                    "reason": "duplicate_transition_id",
                }
            else:
                if pending is None:
                    reason = "unknown_failure"
                elif (
                    proposal.get("failure_id")
                    and pending.get("failure_id")
                    and proposal.get("failure_id") != pending.get("failure_id")
                ):
                    reason = "stale_failure_id"
                elif pre_epoch != current_epoch:
                    reason = "stale_membership_epoch"
                elif not transition:
                    reason = "missing_transition"
                else:
                    reason = None
                if reason is not None:
                    rejected = {
                        "kind": ControlEventKind.RECOVERY_PROPOSAL_REJECTED.value,
                        "rank": proposer_rank,
                        "failed_rank": failed_rank,
                        "transition_id": transition_id,
                        "reason": reason,
                        "pre_membership_epoch": pre_epoch,
                        "current_membership_epoch": current_epoch,
                    }
                else:
                    state.membership_epoch += 1
                    new_epoch = state.membership_epoch
                    state.committed_transition_ids.add(transition_id)
                    state.pending_failures.pop(str(failed_rank), None)
                    committed = {
                        "kind": ControlEventKind.TRANSITION_COMMITTED.value,
                        "rank": failed_rank,
                        "failed_rank": failed_rank,
                        "proposer_rank": proposer_rank,
                        "failure_id": proposal.get("failure_id")
                        or pending.get("failure_id"),
                        "transition": transition,
                        "transition_id": transition_id,
                        "lease_id": pending.get("lease_id"),
                        "pre_membership_epoch": pre_epoch,
                        "post_membership_epoch": new_epoch,
                        "survivor_ranks": proposal.get("survivor_ranks", []),
                        "payload": {
                            "failed_rank": failed_rank,
                            "proposal": proposal.get("plan", {}),
                            "runtime_steps": proposal.get("runtime_steps", []),
                        },
                    }

        return await self._append(run_id, rejected or committed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--export-jsonl", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export = Path(args.export_jsonl) if args.export_jsonl else None
    coordinator = Coordinator(export_jsonl=export)
    web.run_app(
        coordinator.app(),
        host=args.host,
        port=args.port,
        handle_signals=True,
        print=None,
    )


if __name__ == "__main__":
    main()
