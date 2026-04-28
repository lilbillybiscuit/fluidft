from __future__ import annotations

import asyncio
import json

from fluidft.backend.runtime import BoundaryPhase, RecoveryEvent
from fluidft.control.client import _jsonable
from fluidft.control.coordinator import Coordinator
from fluidft.control.protocol import RecoveryProposal


class _Request:
    def __init__(self, run_id: str, body: dict):
        self.match_info = {"run_id": run_id}
        self._body = body

    async def json(self):
        return self._body


def test_control_client_jsonable_serializes_runtime_events():
    payload = _jsonable(
        RecoveryEvent(
            kind="pytorch_ddp_exception",
            phase=BoundaryPhase.BACKWARD,
            boundary_id="step-9",
            failed_ranks=(3,),
            payload={"nested_phase": BoundaryPhase.READY},
        )
    )

    assert payload == {
        "kind": "pytorch_ddp_exception",
        "phase": "backward",
        "boundary_id": "step-9",
        "failed_ranks": [3],
        "collective_id": None,
        "transition": None,
        "safe_to_replay": True,
        "payload": {"nested_phase": "ready"},
    }


def test_coordinator_commits_only_after_runtime_proposal(tmp_path):
    export = tmp_path / "events.jsonl"
    coordinator = Coordinator(export_jsonl=export)

    async def scenario():
        for rank in (0, 1):
            await coordinator.event(
                _Request(
                    "run-a",
                    {
                        "kind": "trainer_ready",
                        "rank": rank,
                        "framework": "fluidft",
                        "world": 2,
                    },
                )
            )
        injected = await coordinator.inject_kill(
            _Request(
                "run-a",
                {
                    "rank": 1,
                    "signal": "SIGKILL",
                    # Chaos injection must not coordinate with FluidFT safety.
                    # The coordinator records this field in payload only.
                    "wait_for_safe_boundary": True,
                },
            )
        )
        killed = await coordinator.event(
            _Request(
                "run-a",
                {
                    "kind": "trainer_killed",
                    "rank": 1,
                    "framework": "fluidft",
                    "signal": "SIGKILL",
                },
            )
        )
        failure_id = json.loads(killed.text)["derived_events"][-1]["failure_id"]
        proposal = await coordinator.event(
            _Request(
                "run-a",
                {
                    "kind": "recovery_proposal",
                    "rank": 0,
                    **_jsonable(
                        RecoveryProposal(
                            failed_rank=1,
                            failure_id=failure_id,
                            transition="drop_unit",
                            pre_membership_epoch=0,
                            survivor_ranks=(0,),
                            proposer_rank=0,
                            plan={"transition": "DropUnit", "axis_name": "dp"},
                            runtime_steps=("rebuild_process_groups",),
                        )
                    ),
                },
            )
        )
        return injected, killed, proposal

    injected_response, killed_response, proposal_response = asyncio.run(scenario())
    payload = json.loads(injected_response.text)
    killed_payload = json.loads(killed_response.text)
    proposal_payload = json.loads(proposal_response.text)

    assert payload["intent"]["kind"] == "fault_intent"
    assert "lease" not in payload
    assert "lease_granted" not in payload
    assert payload["fault"]["kind"] == "fault_injected"
    assert payload["command"]["kind"] == "sidecar_command"
    assert payload["command"]["command"] == "kill"
    assert payload["pending_failure"] is True
    assert killed_payload["derived_events"][-1]["kind"] == "recovery_requested"
    assert proposal_payload["derived_events"][-1]["kind"] == "transition_committed"
    assert proposal_payload["derived_events"][-1]["payload"]["failed_rank"] == 1

    events = coordinator._runs["run-a"].events
    kinds = [event["kind"] for event in events]
    assert "fault_intent" in kinds
    assert "recovery_lease_requested" not in kinds
    assert "recovery_lease_ack" not in kinds
    assert "recovery_lease_granted" not in kinds
    assert "sidecar_command" in kinds
    assert "failure_observed" in kinds
    assert "recovery_requested" in kinds
    assert "recovery_proposal" in kinds
    assert "transition_committed" in kinds

    exported = [json.loads(line) for line in export.read_text().splitlines()]
    assert [event["seq"] for event in exported] == list(range(1, len(exported) + 1))


def test_boundary_phase_updates_rank_safety():
    coordinator = Coordinator()

    response = asyncio.run(
        coordinator.event(
            _Request(
                "run-a",
                {
                    "kind": "boundary_phase",
                    "rank": 2,
                    "phase": "ready",
                    "boundary_id": "step-1",
                    "framework": "fluidft",
                    "step": 1,
                },
            )
        )
    )

    assert json.loads(response.text)["kind"] == "boundary_phase"
    rank_state = coordinator._runs["run-a"].ranks["2"]
    assert rank_state["safe_to_fault"] is True
    assert rank_state["phase"] == "ready"
    assert rank_state["boundary_id"] == "step-1"

    asyncio.run(
        coordinator.event(
            _Request(
                "run-a",
                {
                    "kind": "boundary_phase",
                    "rank": 2,
                    "phase": "optimizer_step",
                    "boundary_id": "step-1",
                    "framework": "fluidft",
                    "step": 1,
                },
            )
        )
    )

    assert coordinator._runs["run-a"].ranks["2"]["safe_to_fault"] is False


def test_forward_phase_is_not_externally_kill_safe():
    coordinator = Coordinator()

    asyncio.run(
        coordinator.event(
            _Request(
                "run-a",
                {
                    "kind": "boundary_phase",
                    "rank": 1,
                    "phase": "forward",
                    "boundary_id": "step-3",
                    "framework": "fluidft",
                    "step": 3,
                },
            )
        )
    )

    assert coordinator._runs["run-a"].ranks["1"]["safe_to_fault"] is False


def test_inject_kill_does_not_wait_for_safe_boundary():
    coordinator = Coordinator()

    async def scenario():
        await coordinator.event(
            _Request(
                "run-a",
                {
                    "kind": "trainer_ready",
                    "rank": 1,
                    "framework": "fluidft",
                    "world": 1,
                },
            )
        )
        return await coordinator.inject_kill(
            _Request(
                "run-a",
                {
                    "rank": 1,
                    "signal": "SIGKILL",
                    "wait_for_safe_boundary": True,
                    "wait_timeout_s": 1.0,
                    "wait_poll_interval_s": 0.0,
                },
            )
        )

    response = asyncio.run(scenario())
    payload = json.loads(response.text)

    assert response.status == 200
    assert payload["fault"]["kind"] == "fault_injected"
    assert payload["pending_failure"] is True
    assert "recovery_lease_ack" not in [
        event["kind"] for event in coordinator._runs["run-a"].events
    ]


def test_pre_ready_failure_aborts_registered_sidecars():
    coordinator = Coordinator()

    async def scenario():
        for rank in (0, 1, 2):
            await coordinator.register_rank(
                _Request(
                    "run-a",
                    {
                        "rank": rank,
                        "framework": "fluidft",
                        "pid": 1000 + rank,
                    },
                )
            )
        await coordinator.inject_kill(
            _Request("run-a", {"rank": 1, "signal": "SIGKILL"})
        )
        return await coordinator.event(
            _Request(
                "run-a",
                {
                    "kind": "trainer_killed",
                    "rank": 1,
                    "framework": "fluidft",
                    "signal": "SIGKILL",
                },
            )
        )

    response = asyncio.run(scenario())
    payload = json.loads(response.text)
    derived = payload["derived_events"]
    kinds = [event["kind"] for event in derived]

    assert "failure_observed" in kinds
    assert "recovery_requested" in kinds
    assert "run_aborted" in kinds
    abort_commands = [
        event
        for event in derived
        if event["kind"] == "sidecar_command" and event["command"] == "abort"
    ]
    assert [event["rank"] for event in abort_commands] == [0, 1, 2]


def test_inject_kill_ignores_unsafe_phase():
    coordinator = Coordinator()
    asyncio.run(
        coordinator.event(
            _Request(
                "run-a",
                {
                    "kind": "boundary_phase",
                    "rank": 1,
                    "phase": "optimizer_step",
                    "boundary_id": "step-3",
                    "framework": "fluidft",
                    "step": 3,
                },
            )
        )
    )

    response = asyncio.run(
        coordinator.inject_kill(
            _Request(
                "run-a",
                {
                    "rank": 1,
                    "signal": "SIGKILL",
                    "wait_for_safe_boundary": True,
                    "wait_timeout_s": 0.0,
                    "wait_poll_interval_s": 0.0,
                },
            )
        )
    )
    payload = json.loads(response.text)

    assert response.status == 200
    assert payload["fault"]["kind"] == "fault_injected"
    assert [event["kind"] for event in coordinator._runs["run-a"].events] == [
        "boundary_phase",
        "fault_intent",
        "fault_injected",
        "sidecar_command",
    ]
