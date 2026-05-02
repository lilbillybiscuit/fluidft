# pragma: legacy
"""Small HTTP coordinator for FluidFT v0.1.

NOTE (legacy): the bench harness in ``examples/real_bench_common.py`` and the
old spare-rank polling path still talk to this Coordinator. New code should
route through the substrate aggregator (``fluidft.runtime.aggregator``) and
the per-rank ``LocalAgentControlPlane``. This file is preserved to keep the
benchmarking flow working — do not extend it.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fluidft.ir import PlanState


@dataclass
class JobState:
    job_id: str
    epoch: int = 0
    ranks: dict[str, dict[str, Any]] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    checkpoints: list[dict[str, Any]] = field(default_factory=list)
    commands: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    plans: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_plan: dict[str, Any] | None = None


class Coordinator:
    def __init__(self, store_path: str | Path | None = None) -> None:
        self.store_path = Path(store_path) if store_path else None
        self.jobs: dict[str, JobState] = {}
        self._lock = threading.Lock()
        if self.store_path and self.store_path.exists():
            self._load()

    def app(self):
        coordinator = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                coordinator._handle(self)

            def do_POST(self):
                coordinator._handle(self)

            def log_message(self, fmt, *args):
                return

        return Handler

    def _handle(self, handler: BaseHTTPRequestHandler) -> None:
        path = urlparse(handler.path).path.strip("/").split("/")
        body = self._read_json(handler)
        try:
            if path == ["v1", "jobs", "register"] and handler.command == "POST":
                response = self.register(body)
            elif len(path) == 4 and path[:2] == ["v1", "ranks"] and path[3] == "heartbeat":
                response = self.heartbeat(path[2], body)
            elif path == ["v1", "events"] and handler.command == "POST":
                response = self.event(body)
            elif len(path) == 4 and path[:2] == ["v1", "jobs"] and path[3] == "state":
                response = self.state(path[2])
            elif len(path) == 5 and path[:2] == ["v1", "jobs"] and path[3:] == ["plan", "dry-run"]:
                response = self.plan_dry_run(path[2], body)
            elif len(path) == 6 and path[:2] == ["v1", "jobs"] and path[3] == "plans":
                response = self.plan_lifecycle(path[2], path[4], path[5], body)
            elif len(path) == 4 and path[:2] == ["v1", "jobs"] and path[3] == "checkpoints":
                response = self.checkpoint(path[2], body)
            elif len(path) == 6 and path[:2] == ["v1", "jobs"] and path[3] == "checkpoints" and path[5] == "commit":
                response = self.commit_checkpoint(path[2], path[4])
            elif len(path) == 4 and path[:2] == ["v1", "jobs"] and path[3] == "latest-committed-checkpoint":
                response = self.latest_committed(path[2])
            elif len(path) == 5 and path[:2] == ["v1", "jobs"] and path[3] == "rank-command":
                response = self.rank_command(path[2], path[4])
            elif len(path) == 6 and path[:2] == ["v1", "jobs"] and path[3] == "rank-command" and path[5] == "ack":
                response = self.ack_command(path[2], path[4], body)
            else:
                self._send(handler, {"error": "not_found", "path": path}, 404)
                return
            self._send(handler, response)
        except Exception as exc:
            self._send(handler, {"error": repr(exc)}, 500)

    def register(self, body: dict[str, Any]) -> dict[str, Any]:
        job_id = str(body.get("job_id") or body.get("job") or "default")
        with self._lock:
            job = self.jobs.setdefault(job_id, JobState(job_id))
            job.events.append({"kind": "job_registered", "ts": time.time(), "payload": body})
            self._save()
        return {"ok": True, "job_id": job_id, "epoch": job.epoch}

    def heartbeat(self, rank: str, body: dict[str, Any]) -> dict[str, Any]:
        job_id = str(body.get("job_id") or "default")
        with self._lock:
            job = self.jobs.setdefault(job_id, JobState(job_id))
            job.ranks[str(rank)] = {**body, "rank": int(rank), "last_heartbeat": time.time()}
            self._save()
        return {"ok": True, "epoch": job.epoch}

    def event(self, body: dict[str, Any]) -> dict[str, Any]:
        job_id = str(body.get("job_id") or "default")
        with self._lock:
            job = self.jobs.setdefault(job_id, JobState(job_id))
            record = {"seq": len(job.events) + 1, "ts": time.time(), **body}
            job.events.append(record)
            self._derive_command(job, record)
            self._save()
        return record

    def state(self, job_id: str) -> dict[str, Any]:
        job = self.jobs.setdefault(job_id, JobState(job_id))
        return {
            "job_id": job.job_id,
            "epoch": job.epoch,
            "ranks": job.ranks,
            "checkpoints": job.checkpoints,
            "last_plan": job.last_plan,
            "plans": job.plans,
            "event_count": len(job.events),
        }

    def plan_dry_run(self, job_id: str, body: dict[str, Any]) -> dict[str, Any]:
        job = self.jobs.setdefault(job_id, JobState(job_id))
        plan = _plan_from_job(job, body.get("event", body))
        job.last_plan = plan
        self._save()
        return plan

    def plan_lifecycle(
        self,
        job_id: str,
        plan_id: str,
        action: str,
        body: dict[str, Any],
    ) -> dict[str, Any]:
        """Per-rank ACK collection plus optional quorum enforcement.

        Quorum is opt-in: pass ``expected_world_size`` in the body of any
        action call to require N distinct ranks ACK that action before the
        plan transitions. Pass ``ack=false`` (with optional ``reason``) to
        record a NACK; one NACK forces an immediate ABORTED transition and
        fans out the abort to other ranks via plan state.

        Without ``expected_world_size``, the coordinator preserves the
        prior single-ACK transition behavior for backward compatibility.
        """
        if action not in {"prepare", "stage", "commit", "abort"}:
            raise ValueError(f"unsupported plan lifecycle action: {action}")
        job = self.jobs.setdefault(job_id, JobState(job_id))
        plan = job.plans.setdefault(
            plan_id,
            {
                "id": plan_id,
                "state": "draft",
                "acks": {"prepare": [], "stage": [], "commit": [], "abort": []},
                "nacks": {"prepare": [], "stage": [], "commit": [], "abort": []},
                "created_at": time.time(),
            },
        )
        plan.setdefault("nacks", {"prepare": [], "stage": [], "commit": [], "abort": []})
        rank = body.get("rank")
        ack_value = body.get("ack", True)
        is_nack = ack_value is False or str(ack_value).lower() == "false"
        expected = body.get("expected_world_size")
        if expected is None:
            expected = plan.get("expected_world_size")
        else:
            expected = int(expected)
            plan["expected_world_size"] = expected

        if rank is not None:
            target_bucket = plan["nacks"] if is_nack else plan["acks"]
            target_bucket.setdefault(action, []).append(str(rank))
            if is_nack and "reason" in body:
                plan.setdefault("nack_reasons", []).append({
                    "rank": str(rank),
                    "action": action,
                    "reason": body["reason"],
                })

        if is_nack:
            current = PlanState(str(plan.get("state", "draft")))
            if current not in {PlanState.COMMITTED, PlanState.ABORTED, PlanState.FAILED}:
                _validate_lifecycle_transition(current, PlanState.ABORTED)
                plan["state"] = PlanState.ABORTED.value
                plan["aborted_at"] = time.time()
                plan["payload"] = body
            job.last_plan = plan
            self._save()
            return plan

        current = PlanState(str(plan.get("state", "draft")))
        transition = {
            "prepare": PlanState.PREPARED,
            "stage": PlanState.STAGED,
            "commit": PlanState.COMMITTING,
            "abort": PlanState.ABORTED,
        }[action]

        if expected is not None and expected > 1:
            unique_acks = len(set(plan["acks"][action]))
            if unique_acks < int(expected):
                plan.setdefault("awaiting_quorum", {})[action] = {
                    "acks": unique_acks,
                    "expected": int(expected),
                }
                plan["updated_at"] = time.time()
                plan["payload"] = body
                self._save()
                return plan
            plan.get("awaiting_quorum", {}).pop(action, None)

        _validate_lifecycle_transition(current, transition)
        plan["state"] = transition.value
        plan["updated_at"] = time.time()
        plan["payload"] = body
        if action == "commit":
            _validate_lifecycle_transition(PlanState.COMMITTING, PlanState.COMMITTED)
            job.epoch += 1
            plan["state"] = PlanState.COMMITTED.value
            plan["committed_at"] = time.time()
            plan["epoch"] = job.epoch
        job.last_plan = plan
        self._save()
        return plan

    def checkpoint(self, job_id: str, body: dict[str, Any]) -> dict[str, Any]:
        job = self.jobs.setdefault(job_id, JobState(job_id))
        checkpoint_id = str(body.get("checkpoint_id") or f"ckpt-{len(job.checkpoints)+1}")
        record = {
            "id": checkpoint_id,
            "path": body.get("path", checkpoint_id),
            "step": int(body.get("step", 0)),
            "epoch": job.epoch,
            "status": "requested",
        }
        job.checkpoints.append(record)
        self._save()
        return record

    def commit_checkpoint(self, job_id: str, checkpoint_id: str) -> dict[str, Any]:
        job = self.jobs.setdefault(job_id, JobState(job_id))
        for record in job.checkpoints:
            if record["id"] == checkpoint_id:
                record["status"] = "committed"
                self._save()
                return record
        raise KeyError(checkpoint_id)

    def latest_committed(self, job_id: str) -> dict[str, Any] | None:
        return self._latest(self.jobs.setdefault(job_id, JobState(job_id)))

    def rank_command(self, job_id: str, rank: str) -> dict[str, Any]:
        job = self.jobs.setdefault(job_id, JobState(job_id))
        commands = job.commands.setdefault(str(rank), [])
        return commands[-1] if commands else {"epoch": job.epoch, "command": "NOOP", "payload": {}}

    def ack_command(self, job_id: str, rank: str, body: dict[str, Any]) -> dict[str, Any]:
        job = self.jobs.setdefault(job_id, JobState(job_id))
        job.events.append({"kind": "rank_command_ack", "rank": rank, "payload": body, "ts": time.time()})
        self._save()
        return {"ok": True}

    def _derive_command(self, job: JobState, event: dict[str, Any]) -> None:
        kind = str(event.get("kind", ""))
        if kind not in {"degrade", "loss"}:
            return
        job.last_plan = _plan_from_job(job, event)
        if kind == "degrade":
            weights = {str(rank): 1.0 for rank in job.ranks}
            weights[str(event.get("rank"))] = float(event.get("alpha", 1.0))
            command = {
                "epoch": job.epoch + 1,
                "command": "UPDATE_WEIGHTS",
                "payload": {
                    "rank_weights": weights,
                    "total_weight": sum(weights.values()),
                    "duration_steps": event.get("steps"),
                },
            }
            for rank in job.ranks:
                job.commands.setdefault(str(rank), []).append(command)
            job.epoch += 1
            job.last_plan = {**(job.last_plan or {}), "command": command}
        elif kind == "loss":
            rank = str(event.get("rank"))
            command = {
                "epoch": job.epoch + 1,
                "command": "EXIT_FOR_RESTART",
                "payload": {"failed_rank": rank, "checkpoint": self._latest(job)},
            }
            for target_rank in job.ranks:
                if target_rank != rank:
                    job.commands.setdefault(str(target_rank), []).append(command)
            job.epoch += 1
            job.last_plan = {**(job.last_plan or {}), "command": command}

    def _latest(self, job: JobState) -> dict[str, Any] | None:
        committed = [c for c in job.checkpoints if c.get("status") == "committed"]
        if not committed:
            return None
        return max(committed, key=lambda c: (int(c.get("step", 0)), str(c.get("id"))))

    def _read_json(self, handler: BaseHTTPRequestHandler) -> dict[str, Any]:
        length = int(handler.headers.get("content-length", "0") or "0")
        if not length:
            return {}
        return json.loads(handler.rfile.read(length).decode())

    def _send(self, handler: BaseHTTPRequestHandler, payload: Any, status: int = 200) -> None:
        data = json.dumps(payload, sort_keys=True).encode()
        handler.send_response(status)
        handler.send_header("content-type", "application/json")
        handler.send_header("content-length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)

    def _load(self) -> None:
        data = json.loads(self.store_path.read_text())
        self.jobs = {
            job_id: JobState(
                job_id=job_id,
                epoch=int(payload.get("epoch", 0)),
                ranks=dict(payload.get("ranks", {})),
                events=list(payload.get("events", [])),
                checkpoints=list(payload.get("checkpoints", [])),
                commands=dict(payload.get("commands", {})),
                plans=dict(payload.get("plans", {})),
                last_plan=payload.get("last_plan"),
            )
            for job_id, payload in data.get("jobs", {}).items()
        }

    def _save(self) -> None:
        if not self.store_path:
            return
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "jobs": {
                job_id: {
                    "epoch": job.epoch,
                    "ranks": job.ranks,
                    "events": job.events,
                    "checkpoints": job.checkpoints,
                    "commands": job.commands,
                    "plans": job.plans,
                    "last_plan": job.last_plan,
                }
                for job_id, job in self.jobs.items()
            }
        }
        self.store_path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--store", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    coordinator = Coordinator(args.store)
    server = ThreadingHTTPServer((args.host, args.port), coordinator.app())
    print(f"fluid coordinator listening on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()


__all__ = ["Coordinator", "JobState", "main"]


def _plan_from_job(job: JobState, event: dict[str, Any]) -> dict[str, Any]:
    import fluidft as fluid

    world_size = max(1, len(job.ranks))
    policy = fluid.RecoveryPolicy()
    if str(event.get("kind", "user_requested_replan")) == "loss" and job.checkpoints:
        policy = fluid.RecoveryPolicy(allow=[fluid.Allow.RestoreCheckpoint])
    state = fluid.simple_dp_state(world_size, policy=policy)
    checkpoint_records = tuple(
        fluid.CheckpointRecord(
            id=str(item["id"]),
            path=str(item.get("path", item["id"])),
            step=int(item.get("step", 0)),
            epoch=int(item.get("epoch", job.epoch)),
            status=fluid.CheckpointStatus(str(item.get("status", "requested"))),
        )
        for item in job.checkpoints
    )
    if checkpoint_records:
        from dataclasses import replace

        state = replace(state, epoch=job.epoch, checkpoints=fluid.CheckpointRegistry(checkpoint_records))
    kind = str(event.get("kind", "user_requested_replan"))
    if kind == "loss":
        resource_event = fluid.ResourceEvent.loss(str(event.get("rank", "0")))
    elif kind == "degrade":
        resource_event = fluid.ResourceEvent.degrade(str(event.get("rank", "0")), float(event.get("alpha", 1.0)))
    else:
        resource_event = fluid.ResourceEvent(
            id=f"{kind}:{len(job.events)}",
            kind=kind,
            subject=str(event.get("rank", "0")),
        )
    decision = fluid.recover(state, resource_event, policy=policy)
    payload = decision.as_dict()
    payload["epoch"] = job.epoch
    payload["command"] = "DRY_RUN"
    return payload


def _validate_lifecycle_transition(current: PlanState, target: PlanState) -> None:
    allowed = {
        PlanState.DRAFT: {PlanState.PREPARED, PlanState.ABORTED, PlanState.FAILED},
        PlanState.PREPARED: {PlanState.STAGED, PlanState.ABORTED, PlanState.FAILED},
        PlanState.STAGED: {PlanState.COMMITTING, PlanState.ABORTED, PlanState.FAILED},
        PlanState.COMMITTING: {PlanState.COMMITTED, PlanState.FAILED},
        PlanState.COMMITTED: set(),
        PlanState.ABORTED: set(),
        PlanState.FAILED: set(),
    }
    if target not in allowed[current]:
        raise ValueError(f"invalid plan lifecycle transition: {current.value} -> {target.value}")
