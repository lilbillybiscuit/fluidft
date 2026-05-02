"""Bootstrap + aggregator service for the lightweight control-plane agent."""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from fluidft.ir import PlanState
from fluidft.runtime.log_etcd import (
    EtcdControlLog,
    MemoryControlLog,
    is_durable_record,
)


@dataclass
class AggregatorRun:
    run_id: str
    seq: int = 0
    epoch: int = 0
    membership_epoch: int = 0
    layout_epoch: int = 0
    ranks: dict[str, dict[str, Any]] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    commands: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    acks: list[dict[str, Any]] = field(default_factory=list)
    plans: dict[str, dict[str, Any]] = field(default_factory=dict)


class BootstrapAggregator:
    def __init__(
        self,
        *,
        parent_url: str = "",
        store_path: str | Path | None = None,
        etcd_endpoint: str | None = None,
        stream_timeout_s: float | None = None,
        stream_keepalive_s: float | None = None,
    ) -> None:
        self.parent_url = parent_url.rstrip("/")
        self.store_path = Path(store_path) if store_path else None
        self.runs: dict[str, AggregatorRun] = {}
        self._condition = threading.Condition(threading.Lock())
        self._lock = self._condition
        self.log = EtcdControlLog(etcd_endpoint) if etcd_endpoint else MemoryControlLog()
        self.stream_timeout_s = float(
            stream_timeout_s
            if stream_timeout_s is not None
            else os.environ.get("FLUIDFT_STREAM_TIMEOUT_S", "30")
        )
        self.stream_keepalive_s = float(
            stream_keepalive_s
            if stream_keepalive_s is not None
            else os.environ.get("FLUIDFT_STREAM_KEEPALIVE_S", "10")
        )

    def app(self):
        aggregator = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                aggregator._handle(self)

            def do_POST(self):
                aggregator._handle(self)

            def log_message(self, fmt, *args):
                return

        return Handler

    def join(self, body: dict[str, Any]) -> dict[str, Any]:
        run_id = str(body.get("run_id") or "default")
        rank = str(body.get("rank", "0"))
        with self._lock:
            run = self.runs.setdefault(run_id, AggregatorRun(run_id))
            run.ranks[rank] = {
                **body,
                "rank": int(rank),
                "joined_at": time.time(),
                "last_seen": time.time(),
            }
            run.seq += 1
            record = {
                "seq": run.seq,
                "run_id": run_id,
                "rank": int(rank),
                "epoch": run.epoch,
                "membership_epoch": run.membership_epoch,
                "layout_epoch": run.layout_epoch,
                "event_id": body.get("event_id") or f"{run_id}:join:{rank}:{run.seq}",
                "kind": "rank_joined",
                "ts": time.time(),
                **body,
            }
            run.events.append(record)
            self.log.append(run_id, record)
            after_seq = run.seq
            self._save()
            self._condition.notify_all()
        return {
            "ok": True,
            "run_id": run_id,
            "rank": int(rank),
            "epoch": self.runs[run_id].epoch,
            "parent": self.parent_url,
            "backup_parents": [],
            "after_seq": after_seq,
        }

    def event(self, body: dict[str, Any]) -> dict[str, Any]:
        run_id = str(body.get("run_id") or "default")
        rank = str(body.get("rank", "0"))
        with self._lock:
            run = self.runs.setdefault(run_id, AggregatorRun(run_id))
            kind = str(body.get("kind", "event"))
            if kind == "plan_submitted":
                return self._submit_plan_locked(run, body, int(rank))
            if kind == "plan_ack":
                return self._ack_plan_locked(run, body, int(rank))
            record = self._append_event_locked(run, body, int(rank))
            run.ranks.setdefault(rank, {"rank": int(rank)})["last_seen"] = time.time()
            # Promote spare-lease events to per-rank commands so dormant spares
            # waiting on `commands_after(seq)` wake up without polling the
            # legacy Coordinator. `target_ranks` is honored by
            # `_enqueue_command_locked`; for back-compat we fall back to the
            # event's `spare_ranks` when no explicit target list is set.
            if kind == "lease_spare":
                targets = body.get("target_ranks") or body.get("spare_ranks") or ()
                self._enqueue_command_locked(
                    run,
                    {
                        "kind": "lease_spare",
                        "command": "LEASE_SPARE",
                        "spare_ranks": list(body.get("spare_ranks") or ()),
                        "target_ranks": [int(r) for r in targets],
                        "replica_id": body.get("replica_id"),
                        "replaces_rank": body.get("replaces_rank"),
                        "metadata": body.get("metadata") or {},
                        "payload": record,
                    },
                )
            self._save()
            self._condition.notify_all()
            return record

    def events_after(self, run_id: str, after: int) -> list[dict[str, Any]]:
        with self._lock:
            run = self.runs.setdefault(run_id, AggregatorRun(run_id))
            return [event for event in run.events if int(event.get("seq", 0)) > int(after)]

    def commands_after(self, run_id: str, rank: str, after: int) -> list[dict[str, Any]]:
        with self._lock:
            run = self.runs.setdefault(run_id, AggregatorRun(run_id))
            commands = run.commands.get(str(rank), []) + run.commands.get("*", [])
            return [
                command
                for command in commands
                if int(command.get("seq", 0)) > int(after)
            ]

    def ack_command(self, body: dict[str, Any]) -> dict[str, Any]:
        run_id = str(body.get("run_id") or "default")
        with self._lock:
            run = self.runs.setdefault(run_id, AggregatorRun(run_id))
            record = {"ts": time.time(), **body}
            run.acks.append(record)
            self._save()
        return {"ok": True}

    def state(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            run = self.runs.setdefault(run_id, AggregatorRun(run_id))
            return {
                "run_id": run.run_id,
                "epoch": run.epoch,
                "membership_epoch": run.membership_epoch,
                "layout_epoch": run.layout_epoch,
                "last_seq": run.seq,
                "ranks": run.ranks,
                "event_count": len(run.events),
                "ack_count": len(run.acks),
                "plans": run.plans,
            }

    def _append_event_locked(
        self,
        run: AggregatorRun,
        body: dict[str, Any],
        rank: int,
    ) -> dict[str, Any]:
        run.seq += 1
        record = {
            "seq": run.seq,
            "run_id": run.run_id,
            "rank": int(rank),
            "epoch": run.epoch,
            "membership_epoch": run.membership_epoch,
            "layout_epoch": run.layout_epoch,
            "event_id": body.get("event_id") or f"{run.run_id}:{run.seq}",
            "ts": time.time(),
            **body,
        }
        run.events.append(record)
        if is_durable_record(record):
            self.log.append(run.run_id, record)
        return record

    def _submit_plan_locked(
        self,
        run: AggregatorRun,
        body: dict[str, Any],
        rank: int,
    ) -> dict[str, Any]:
        submitted = self._append_event_locked(run, body, rank)
        plan_id = str(body.get("plan_id") or body.get("id") or submitted["event_id"])
        invalidation = self._plan_invalidation_locked(run, body)
        plan = {
            "id": plan_id,
            "state": PlanState.DRAFT.value,
            "submitted": submitted,
            "acks": {"stage": [], "commit": []},
            "created_at": time.time(),
            "base_log_seq": int(body.get("base_log_seq", 0)),
            "base_membership_epoch": int(body.get("base_membership_epoch", run.membership_epoch)),
            "base_layout_epoch": int(body.get("base_layout_epoch", run.layout_epoch)),
        }
        run.plans[plan_id] = plan
        if invalidation is not None:
            rejected = self._reject_plan_locked(run, plan, invalidation)
            self._save()
            self._condition.notify_all()
            return rejected
        plan["state"] = PlanState.PREPARED.value
        prepared = self._append_event_locked(
            run,
            {
                "kind": "plan_prepared",
                "plan_id": plan_id,
                "base_log_seq": plan["base_log_seq"],
                "base_membership_epoch": plan["base_membership_epoch"],
                "base_layout_epoch": plan["base_layout_epoch"],
                "payload": body,
            },
            rank,
        )
        plan["prepared"] = prepared
        self._enqueue_command_locked(
            run,
            {
                "kind": "plan_prepared",
                "command": "PLAN_PREPARED",
                "plan_id": plan_id,
                "payload": prepared,
            },
        )
        self._save()
        self._condition.notify_all()
        return prepared

    def _ack_plan_locked(
        self,
        run: AggregatorRun,
        body: dict[str, Any],
        rank: int,
    ) -> dict[str, Any]:
        plan_id = str(body.get("plan_id") or "")
        plan = run.plans.get(plan_id)
        if plan is None:
            rejected = self._append_event_locked(
                run,
                {
                    "kind": "plan_rejected",
                    "plan_id": plan_id,
                    "reason": "unknown_plan",
                },
                rank,
            )
            self._save()
            self._condition.notify_all()
            return rejected
        action = str(body.get("action") or "stage")
        expected = int(body.get("expected_world_size") or 1)
        ack_bucket = plan.setdefault("acks", {}).setdefault(action, [])
        ack_bucket.append(str(rank))
        if len(set(ack_bucket)) < expected:
            recorded = self._append_event_locked(
                run,
                {
                    "kind": "plan_ack_recorded",
                    "plan_id": plan_id,
                    "action": action,
                    "acks": len(set(ack_bucket)),
                    "expected": expected,
                },
                rank,
            )
            self._save()
            self._condition.notify_all()
            return recorded
        if action == "stage":
            return self._stage_plan_locked(run, plan, rank)
        if action == "commit":
            return self._commit_plan_locked(run, plan, rank)
        return self._reject_plan_locked(run, plan, {"reason": f"unsupported_plan_action:{action}"})

    def _stage_plan_locked(
        self,
        run: AggregatorRun,
        plan: dict[str, Any],
        rank: int,
    ) -> dict[str, Any]:
        if plan.get("state") != PlanState.PREPARED.value:
            return self._reject_plan_locked(run, plan, {"reason": "plan_not_prepared"})
        invalidation = self._plan_invalidation_locked(run, plan["submitted"])
        if invalidation is not None:
            return self._reject_plan_locked(run, plan, invalidation)
        plan["state"] = PlanState.STAGED.value
        staged = self._append_event_locked(
            run,
            {"kind": "plan_staged", "plan_id": plan["id"]},
            rank,
        )
        plan["staged"] = staged
        self._enqueue_command_locked(
            run,
            {
                "kind": "plan_staged",
                "command": "PLAN_STAGED",
                "plan_id": plan["id"],
                "payload": staged,
            },
        )
        self._save()
        self._condition.notify_all()
        return staged

    def _commit_plan_locked(
        self,
        run: AggregatorRun,
        plan: dict[str, Any],
        rank: int,
    ) -> dict[str, Any]:
        if plan.get("state") != PlanState.STAGED.value:
            return self._reject_plan_locked(run, plan, {"reason": "plan_not_staged"})
        invalidation = self._plan_invalidation_locked(run, plan["submitted"])
        if invalidation is not None:
            return self._reject_plan_locked(run, plan, invalidation)
        plan["state"] = PlanState.COMMITTING.value
        committing = self._append_event_locked(
            run,
            {"kind": "plan_committing", "plan_id": plan["id"]},
            rank,
        )
        plan["committing"] = committing
        next_membership_epoch = int(plan["submitted"].get("next_membership_epoch", run.membership_epoch))
        next_layout_epoch = int(plan["submitted"].get("next_layout_epoch", run.layout_epoch + 1))
        advanced = self.log.compare_and_advance_epochs(
            run.run_id,
            expected_membership_epoch=int(plan["base_membership_epoch"]),
            expected_layout_epoch=int(plan["base_layout_epoch"]),
            next_membership_epoch=next_membership_epoch,
            next_layout_epoch=next_layout_epoch,
        )
        if not advanced:
            return self._reject_plan_locked(run, plan, {"reason": "epoch_cas_failed"})
        run.membership_epoch = next_membership_epoch
        run.layout_epoch = next_layout_epoch
        run.epoch = next_layout_epoch
        plan["state"] = PlanState.COMMITTED.value
        committed = self._append_event_locked(
            run,
            {
                "kind": "plan_committed",
                "plan_id": plan["id"],
                "membership_epoch": run.membership_epoch,
                "layout_epoch": run.layout_epoch,
                "payload": plan["submitted"],
            },
            rank,
        )
        plan["committed"] = committed
        self._enqueue_command_locked(
            run,
            {
                "kind": "plan_committed",
                "command": "PLAN_COMMITTED",
                "plan_id": plan["id"],
                "payload": committed,
            },
        )
        self._save()
        self._condition.notify_all()
        return committed

    def _reject_plan_locked(
        self,
        run: AggregatorRun,
        plan: dict[str, Any],
        invalidation: dict[str, Any],
    ) -> dict[str, Any]:
        plan["state"] = PlanState.FAILED.value
        rejected = self._append_event_locked(
            run,
            {
                "kind": "plan_rejected",
                "plan_id": plan["id"],
                "reason": invalidation.get("reason", "invalidated"),
                "offending_event_ids": invalidation.get("offending_event_ids", []),
            },
            int(plan.get("submitted", {}).get("rank", 0)),
        )
        plan["rejected"] = rejected
        self._enqueue_command_locked(
            run,
            {
                "kind": "plan_rejected",
                "command": "PLAN_REJECTED",
                "plan_id": plan["id"],
                "payload": rejected,
            },
        )
        self._save()
        self._condition.notify_all()
        return rejected

    def _plan_invalidation_locked(
        self,
        run: AggregatorRun,
        submitted: dict[str, Any],
    ) -> dict[str, Any] | None:
        base_log_seq = int(submitted.get("base_log_seq", 0))
        checkpoint_mode = str(submitted.get("checkpoint_mode", "fixed"))
        depends_on = {str(item) for item in submitted.get("depends_on_plans", [])}
        invalidating: list[dict[str, Any]] = []
        for event in run.events:
            seq = int(event.get("seq", 0))
            if seq <= base_log_seq or event.get("event_id") == submitted.get("event_id"):
                continue
            kind = str(event.get("kind", ""))
            if kind in {
                "membership_epoch_changed",
                "layout_epoch_changed",
                "rank_joined",
                "rank_left",
                "trainer_exited",
                "resource_event_recorded",
                "policy_changed",
                "capabilities_changed",
                "plan_committed",
            }:
                invalidating.append(event)
            elif kind in {"plan_aborted", "plan_failed", "plan_rejected"}:
                if str(event.get("plan_id")) in depends_on:
                    invalidating.append(event)
            elif kind == "checkpoint_committed" and checkpoint_mode == "latest":
                invalidating.append(event)
        if not invalidating:
            return None
        return {
            "reason": "stale_base_log",
            "offending_event_ids": [event.get("event_id") for event in invalidating],
        }

    def _enqueue_command_locked(self, run: AggregatorRun, command: dict[str, Any]) -> dict[str, Any]:
        run.seq += 1
        record = {
            "seq": run.seq,
            "run_id": run.run_id,
            "epoch": run.epoch,
            "membership_epoch": run.membership_epoch,
            "layout_epoch": run.layout_epoch,
            "event_id": command.get("event_id") or f"{run.run_id}:cmd:{run.seq}",
            "ts": time.time(),
            **command,
        }
        # Optional `target_ranks`: when present and non-empty, enqueue the
        # command only into the addressed ranks' streams. The spare-lease
        # path uses this to wake a specific dormant rank without spamming the
        # other workers. Default behaviour (broadcast to every joined rank)
        # is preserved when `target_ranks` is missing or empty.
        targets_raw = command.get("target_ranks")
        if targets_raw:
            target_ranks = {str(int(r)) for r in targets_raw}
            for rank in target_ranks:
                run.commands.setdefault(rank, []).append(record)
        else:
            for rank in run.ranks:
                run.commands.setdefault(rank, []).append(record)
        if is_durable_record(record):
            self.log.append(run.run_id, record)
        return record

    def _handle(self, handler: BaseHTTPRequestHandler) -> None:
        parsed = urlparse(handler.path)
        path = parsed.path.strip("/").split("/")
        query = parse_qs(parsed.query)
        body = self._read_json(handler)
        try:
            if path == ["healthz"]:
                self._send(handler, {"ok": True})
            elif path == ["v1", "join"] and handler.command == "POST":
                self._send(handler, self.join(body))
            elif path == ["v1", "events"] and handler.command == "POST":
                self._send(handler, self.event(body))
            elif path == ["v1", "events"] and handler.command == "GET":
                run_id = str(query.get("run_id", ["default"])[0])
                after = int(query.get("after", ["0"])[0])
                self._send(handler, {"events": self.events_after(run_id, after)})
            elif path == ["v1", "events", "stream"] and handler.command == "GET":
                run_id = str(query.get("run_id", ["default"])[0])
                after = int(query.get("after", ["0"])[0])
                self._send_sse_wait(handler, lambda: self.events_after(run_id, after))
            elif path == ["v1", "commands"] and handler.command == "GET":
                run_id = str(query.get("run_id", ["default"])[0])
                rank = str(query.get("rank", ["0"])[0])
                after = int(query.get("after", ["0"])[0])
                self._send(handler, {"commands": self.commands_after(run_id, rank, after)})
            elif path == ["v1", "commands", "stream"] and handler.command == "GET":
                run_id = str(query.get("run_id", ["default"])[0])
                rank = str(query.get("rank", ["0"])[0])
                after = int(query.get("after", ["0"])[0])
                self._send_sse_wait(handler, lambda: self.commands_after(run_id, rank, after))
            elif path == ["v1", "commands", "ack"] and handler.command == "POST":
                self._send(handler, self.ack_command(body))
            elif path == ["v1", "route", "heartbeat"] and handler.command == "POST":
                self._send(handler, self.route_heartbeat(body))
            elif path == ["v1", "membership"] and handler.command == "GET":
                run_id = str(query.get("run_id", ["default"])[0])
                self._send(handler, self.state(run_id))
            else:
                self._send(handler, {"error": "not_found", "path": path}, 404)
        except Exception as exc:
            self._send(handler, {"error": repr(exc)}, 500)

    def _read_json(self, handler: BaseHTTPRequestHandler) -> dict[str, Any]:
        length = int(handler.headers.get("content-length", "0") or "0")
        if not length:
            return {}
        return json.loads(handler.rfile.read(length).decode("utf-8"))

    def route_heartbeat(self, body: dict[str, Any]) -> dict[str, Any]:
        run_id = str(body.get("run_id") or "default")
        rank = str(body.get("rank", "0"))
        with self._lock:
            run = self.runs.setdefault(run_id, AggregatorRun(run_id))
            rank_state = run.ranks.setdefault(rank, {"rank": int(rank)})
            rank_state.update(body)
            rank_state["last_route_heartbeat"] = time.time()
            self._save()
        return {"ok": True, "epoch": self.runs[run_id].epoch}

    def _send(self, handler: BaseHTTPRequestHandler, payload: Any, status: int = 200) -> None:
        data = json.dumps(payload, sort_keys=True).encode("utf-8")
        handler.send_response(status)
        handler.send_header("content-type", "application/json")
        handler.send_header("content-length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)

    def _send_sse(self, handler: BaseHTTPRequestHandler, records: list[dict[str, Any]]) -> None:
        chunks = [
            f"data: {json.dumps(record, sort_keys=True)}\n\n".encode("utf-8")
            for record in records
        ]
        body = b"".join(chunks)
        handler.send_response(200)
        handler.send_header("content-type", "text/event-stream")
        handler.send_header("cache-control", "no-cache")
        handler.send_header("content-length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _send_sse_wait(self, handler: BaseHTTPRequestHandler, records_factory) -> None:
        handler.send_response(200)
        handler.send_header("content-type", "text/event-stream")
        handler.send_header("cache-control", "no-cache")
        handler.end_headers()
        deadline = time.time() + self.stream_timeout_s
        next_keepalive = time.time() + self.stream_keepalive_s
        while True:
            records = records_factory()
            if records:
                for record in records:
                    handler.wfile.write(
                        f"data: {json.dumps(record, sort_keys=True)}\n\n".encode("utf-8")
                    )
                handler.wfile.flush()
                return
            now = time.time()
            if now >= deadline:
                return
            if now >= next_keepalive:
                handler.wfile.write(b": keep-alive\n\n")
                handler.wfile.flush()
                next_keepalive = now + self.stream_keepalive_s
            with self._condition:
                self._condition.wait(timeout=min(0.25, max(0.0, deadline - now)))

    def _save(self) -> None:
        if not self.store_path:
            return
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "runs": {
                run_id: {
                    "seq": run.seq,
                    "epoch": run.epoch,
                    "membership_epoch": run.membership_epoch,
                    "layout_epoch": run.layout_epoch,
                    "ranks": run.ranks,
                    "events": run.events,
                    "commands": run.commands,
                    "acks": run.acks,
                    "plans": run.plans,
                }
                for run_id, run in self.runs.items()
            }
        }
        self.store_path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--store", default=None)
    parser.add_argument("--parent-url", default="")
    parser.add_argument("--etcd", default=None)
    parser.add_argument("--stream-timeout-s", type=float, default=None)
    parser.add_argument("--stream-keepalive-s", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    service = BootstrapAggregator(
        parent_url=args.parent_url or f"http://{args.host}:{args.port}",
        store_path=args.store,
        etcd_endpoint=args.etcd,
        stream_timeout_s=args.stream_timeout_s,
        stream_keepalive_s=args.stream_keepalive_s,
    )
    server = ThreadingHTTPServer((args.host, args.port), service.app())
    print(f"fluid aggregator listening on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()


__all__ = ["AggregatorRun", "BootstrapAggregator", "main"]
