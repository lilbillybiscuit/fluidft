from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib import request

import pytest

from fluidft.core.state import CheckpointRecord, CheckpointRegistry, CheckpointStatus
from fluidft.runtime.coordinator import Coordinator


REPO_ROOT = Path(__file__).resolve().parents[3]


@contextmanager
def running_coordinator(tmp_path):
    coordinator = Coordinator(tmp_path / "coordinator.json")
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), coordinator.app())
    except OSError as exc:
        pytest.skip(f"local socket launch unavailable: {exc}")

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def json_request(method: str, base_url: str, path: str, body: dict | None = None):
    data = None if body is None else json.dumps(body).encode()
    req = request.Request(
        f"{base_url}{path}",
        data=data,
        headers={"content-type": "application/json"},
        method=method,
    )
    with request.urlopen(req, timeout=10) as response:
        return json.loads(response.read().decode())


def run_fluidctl(base_url: str, job: str, *args: str) -> dict | list:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "fluidft.cli.fluidctl",
            "--url",
            base_url,
            "--job",
            job,
            *args,
        ],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout
    return json.loads(result.stdout)


def test_coordinator_lifecycle_endpoints_and_degrade_plan(tmp_path):
    job = "lifecycle-it"
    with running_coordinator(tmp_path) as base:
        registered = json_request("POST", base, "/v1/jobs/register", {"job_id": job})
        assert registered == {"ok": True, "job_id": job, "epoch": 0}

        for rank in ("0", "1"):
            heartbeat = json_request(
                "POST",
                base,
                f"/v1/ranks/{rank}/heartbeat",
                {"job_id": job, "world_size": 2, "device": "cpu"},
            )
            assert heartbeat == {"ok": True, "epoch": 0}

        dry_run = json_request(
            "POST",
            base,
            f"/v1/jobs/{job}/plan/dry-run",
            {"event": {"kind": "degrade", "rank": 1, "alpha": 0.25}},
        )
        assert dry_run["ok"] is True
        assert dry_run["selected"]["action"] == "rebalance_work"
        assert dry_run["selected"]["ops"][0]["inputs"]["rank_weights"] == {
            "0": 1.0,
            "1": 0.25,
        }
        assert dry_run["command"] == "DRY_RUN"

        for action, expected_state in (
            ("prepare", "prepared"),
            ("stage", "staged"),
            ("commit", "committed"),
        ):
            plan = json_request(
                "POST",
                base,
                f"/v1/jobs/{job}/plans/plan-1/{action}",
                {"rank": 0},
            )
            assert plan["state"] == expected_state
            assert "0" in plan["acks"][action]

        state = json_request("GET", base, f"/v1/jobs/{job}/state")
        assert state["epoch"] == 1
        assert sorted(state["ranks"]) == ["0", "1"]
        assert state["last_plan"]["id"] == "plan-1"


def test_coordinator_rejects_invalid_plan_lifecycle_order(tmp_path):
    job = "bad-lifecycle-it"
    with running_coordinator(tmp_path) as base:
        json_request("POST", base, "/v1/jobs/register", {"job_id": job})
        req = request.Request(
            f"{base}/v1/jobs/{job}/plans/plan-1/commit",
            data=json.dumps({"rank": 0}).encode(),
            headers={"content-type": "application/json"},
            method="POST",
        )

        with pytest.raises(Exception):
            request.urlopen(req, timeout=10)


def test_fluidctl_status_checkpoint_and_inject_commands(tmp_path):
    job = "cli-it"
    with running_coordinator(tmp_path) as base:
        json_request("POST", base, "/v1/jobs/register", {"job_id": job})
        for rank in ("0", "1"):
            json_request(
                "POST",
                base,
                f"/v1/ranks/{rank}/heartbeat",
                {"job_id": job, "world_size": 2},
            )

        checkpoint = run_fluidctl(
            base,
            job,
            "checkpoint",
            "--id",
            "cli-ckpt-1",
            "--path",
            str(tmp_path / "cli-ckpt-1"),
            "--step",
            "3",
        )
        assert checkpoint["status"] == "requested"
        assert checkpoint["step"] == 3

        committed = run_fluidctl(base, job, "checkpoint", "--id", "cli-ckpt-1", "--commit")
        assert committed["status"] == "committed"

        checkpoints = run_fluidctl(base, job, "checkpoints")
        assert [item["id"] for item in checkpoints] == ["cli-ckpt-1"]

        event = run_fluidctl(base, job, "inject", "degrade", "--rank", "1", "--alpha", "0.5")
        assert event["kind"] == "degrade"
        assert event["rank"] == 1

        layout = run_fluidctl(base, job, "layout")
        assert layout["epoch"] == 1
        assert layout["last_plan"]["command"]["command"] == "UPDATE_WEIGHTS"


def test_fluidctl_planner_simulate_writes_handoff_artifacts(tmp_path):
    payload = run_fluidctl(
        "http://127.0.0.1:9",
        "unused",
        "planner",
        "simulate",
        "--out-dir",
        str(tmp_path / "planner"),
    )

    assert len(payload["scenarios"]) >= 10
    ids = {item["id"] for item in payload["scenarios"]}
    assert {
        "slow_dp_replica",
        "tp_rank_failure_state_recoverable",
        "pp_stage_failure",
        "cp_worker_failure",
        "join_spare_devices",
    } <= ids
    for path in payload["artifacts"].values():
        assert Path(path).exists()


def test_checkpoint_latest_committed_registry_and_coordinator(tmp_path):
    registry = CheckpointRegistry(
        (
            CheckpointRecord(
                id="old",
                path="/tmp/old",
                step=10,
                epoch=0,
                status=CheckpointStatus.COMMITTED,
            ),
            CheckpointRecord(
                id="newer-pending",
                path="/tmp/newer-pending",
                step=20,
                epoch=0,
                status=CheckpointStatus.REQUESTED,
            ),
            CheckpointRecord(
                id="new",
                path="/tmp/new",
                step=10,
                epoch=1,
                status=CheckpointStatus.COMMITTED,
            ),
        )
    )
    assert registry.latest_committed().id == "new"

    job = "checkpoint-it"
    with running_coordinator(tmp_path) as base:
        assert json_request("GET", base, f"/v1/jobs/{job}/latest-committed-checkpoint") is None
        json_request(
            "POST",
            base,
            f"/v1/jobs/{job}/checkpoints",
            {"checkpoint_id": "ckpt-1", "path": "/tmp/ckpt-1", "step": 1},
        )
        json_request(
            "POST",
            base,
            f"/v1/jobs/{job}/checkpoints",
            {"checkpoint_id": "ckpt-2", "path": "/tmp/ckpt-2", "step": 5},
        )
        assert json_request("GET", base, f"/v1/jobs/{job}/latest-committed-checkpoint") is None

        first = json_request("POST", base, f"/v1/jobs/{job}/checkpoints/ckpt-1/commit", {})
        assert first["status"] == "committed"
        assert json_request("GET", base, f"/v1/jobs/{job}/latest-committed-checkpoint")["id"] == "ckpt-1"

        second = json_request("POST", base, f"/v1/jobs/{job}/checkpoints/ckpt-2/commit", {})
        assert second["status"] == "committed"
        assert json_request("GET", base, f"/v1/jobs/{job}/latest-committed-checkpoint")["id"] == "ckpt-2"


def test_loss_event_plans_restore_from_latest_committed_checkpoint(tmp_path):
    job = "restore-it"
    with running_coordinator(tmp_path) as base:
        json_request("POST", base, "/v1/jobs/register", {"job_id": job})
        for rank in ("0", "1"):
            json_request(
                "POST",
                base,
                f"/v1/ranks/{rank}/heartbeat",
                {"job_id": job, "world_size": 2},
            )
        json_request(
            "POST",
            base,
            f"/v1/jobs/{job}/checkpoints",
            {"checkpoint_id": "restore-ckpt", "path": "/tmp/restore-ckpt", "step": 7},
        )
        json_request("POST", base, f"/v1/jobs/{job}/checkpoints/restore-ckpt/commit", {})

        event = json_request("POST", base, "/v1/events", {"job_id": job, "kind": "loss", "rank": 1})
        assert event["kind"] == "loss"

        survivor_command = json_request("GET", base, f"/v1/jobs/{job}/rank-command/0")
        assert survivor_command["command"] == "EXIT_FOR_RESTART"
        assert survivor_command["payload"]["failed_rank"] == "1"
        assert survivor_command["payload"]["checkpoint"]["id"] == "restore-ckpt"

        failed_rank_command = json_request("GET", base, f"/v1/jobs/{job}/rank-command/1")
        assert failed_rank_command["command"] == "NOOP"

        state = json_request("GET", base, f"/v1/jobs/{job}/state")
        assert state["epoch"] == 1
        assert state["last_plan"]["selected"]["action"] == "restore_checkpoint"
        checkpoint_ops = [
            op
            for op in state["last_plan"]["selected"]["ops"]
            if op["kind"] == "load_checkpoint"
        ]
        assert checkpoint_ops[0]["inputs"] == {
            "checkpoint_id": "restore-ckpt",
            "path": "/tmp/restore-ckpt",
        }
