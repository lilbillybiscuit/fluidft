from __future__ import annotations

import threading
import time
import socket
from http.server import ThreadingHTTPServer
from urllib import request

from fluidft.api.session import session
from fluidft.control.local_agent import LocalAgentControlPlane
from fluidft.runtime.agent import RankControlAgent
from fluidft.runtime.aggregator import BootstrapAggregator
from fluidft.runtime.control_store import build_etcd_members, select_etcd_member_ranks
from fluidft.runtime.log_etcd import MemoryControlLog


def _serve(server: ThreadingHTTPServer) -> threading.Thread:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return thread


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.close()
    return port


def test_rank_agent_to_aggregator_sse_and_poll(tmp_path) -> None:
    aggregator = BootstrapAggregator(stream_timeout_s=0.2, stream_keepalive_s=0.05)
    server = ThreadingHTTPServer(("127.0.0.1", 0), aggregator.app())
    _serve(server)
    host, port = server.server_address
    bootstrap = f"http://{host}:{port}"

    socket_path = tmp_path / "rank-0.sock"
    agent = RankControlAgent(
        run_id="test-run",
        rank=0,
        world_size=1,
        bootstrap_url=bootstrap,
        socket_path=socket_path,
    )
    agent_thread = threading.Thread(target=agent.serve_forever, daemon=True)
    agent_thread.start()
    deadline = time.time() + 5
    while time.time() < deadline and not socket_path.exists():
        time.sleep(0.01)

    client = LocalAgentControlPlane(socket_path, run_id="test-run", rank=0)
    assert client.healthz() and client.healthz()["ok"]

    registered = client.register_rank(world_size=1)
    assert registered is not None
    assert registered["kind"] == "rank_registered"

    proposal = client.event("recovery_proposal", transition="noop")
    assert proposal is not None
    assert proposal["kind"] == "recovery_proposal"
    assert not any(command.get("kind") == "transition_committed" for command in agent.commands_after(0))

    prepared = client.submit_plan(
        plan_id="plan-1",
        base_log_seq=proposal["seq"],
        base_membership_epoch=0,
        base_layout_epoch=0,
        events_covered=[proposal["event_id"]],
        target_layout_summary={"epoch": 1},
        certificate={"valid": True},
        cost={"score": 0.0},
        runtime_steps=[],
    )
    assert prepared is not None
    assert prepared["kind"] == "plan_prepared"
    staged = client.ack_plan("plan-1", action="stage")
    assert staged is not None
    assert staged["kind"] == "plan_staged"
    committed = client.ack_plan("plan-1", action="commit")
    assert committed is not None
    assert committed["kind"] == "plan_committed"

    commands = list(client.stream_commands(after_seq=0))
    assert any(command.get("kind") == "plan_committed" for command in commands)

    polled = client.events_after(0)
    assert any(event.get("kind") == "rank_registered" for event in polled)

    agent.shutdown()
    server.shutdown()


def test_fluid_session_autostarts_rank0_aggregator_and_agent(tmp_path, monkeypatch) -> None:
    port = _free_port()
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("FLUIDFT_CONTROL_PORT", str(port))
    monkeypatch.setenv("FLUIDFT_CONTROL_STORE", "memory")

    socket_path = tmp_path / "session-agent.sock"
    with session(
        control="auto",
        agent_socket=str(socket_path),
        job_name="session-test",
        control_store="memory",
    ) as sess:
        assert sess.control_plane is not None
        event = sess.control_plane.event("session_test")
        assert event is not None
        assert event["kind"] == "session_test"
        membership = sess.control_plane.membership()
        assert membership is not None
        assert membership["parent"] == f"http://127.0.0.1:{port}"


def test_fluid_session_nonzero_rank_derives_bootstrap(tmp_path, monkeypatch) -> None:
    aggregator = BootstrapAggregator()
    server = ThreadingHTTPServer(("127.0.0.1", 0), aggregator.app())
    _serve(server)
    host, port = server.server_address

    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("MASTER_ADDR", str(host))
    monkeypatch.setenv("FLUIDFT_CONTROL_PORT", str(port))
    monkeypatch.setenv("FLUIDFT_CONTROL_STORE", "memory")

    socket_path = tmp_path / "rank-1.sock"
    with session(
        control="auto",
        agent_socket=str(socket_path),
        job_name="derive-bootstrap-test",
        control_store="memory",
    ) as sess:
        assert sess.control_plane is not None
        event = sess.control_plane.event("rank1_event")
        assert event is not None
        assert event["rank"] == 1
        state = aggregator.state("derive-bootstrap-test")
        assert "1" in state["ranks"]

    server.shutdown()


def test_stream_returns_on_timeout_without_records() -> None:
    aggregator = BootstrapAggregator(stream_timeout_s=0.1, stream_keepalive_s=0.05)
    server = ThreadingHTTPServer(("127.0.0.1", 0), aggregator.app())
    _serve(server)
    host, port = server.server_address
    started = time.time()
    with request.urlopen(
        f"http://{host}:{port}/v1/events/stream?run_id=stream-test&after=999",
        timeout=1,
    ) as response:
        assert response.status == 200
        body = response.read().decode("utf-8")
    assert "data:" not in body
    assert time.time() - started < 1.0
    server.shutdown()


def test_memory_control_log_append_sequences_are_unique_under_threads() -> None:
    log = MemoryControlLog()
    records: list[dict] = []
    lock = threading.Lock()

    def append(index: int) -> None:
        stored = log.append("cas-test", {"kind": "plan_submitted", "index": index})
        with lock:
            records.append(stored)

    threads = [threading.Thread(target=append, args=(index,)) for index in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    seqs = [record["durable_seq"] for record in records]
    assert sorted(seqs) == list(range(1, 21))


def test_auto_etcd_member_selection_is_deterministic_and_host_aware() -> None:
    hosts = {0: "a", 1: "a", 2: "b", 3: "b", 4: "c", 5: "c"}
    first = select_etcd_member_ranks(
        run_id="run",
        world_size=6,
        replicas=3,
        rank_to_host=hosts,
    )
    second = select_etcd_member_ranks(
        run_id="run",
        world_size=6,
        replicas=3,
        rank_to_host=hosts,
    )
    assert first == second
    assert len({hosts[rank] for rank in first}) == 3


def test_auto_etcd_member_ports_are_offset_for_colocated_ranks() -> None:
    members = build_etcd_members(
        selected_ranks=[0, 1, 2],
        rank_to_host={0: "host-a", 1: "host-a", 2: "host-a"},
        client_port=2379,
        peer_port=2380,
    )
    ports = {port for member in members for port in (member.client_port, member.peer_port)}
    assert len(ports) == 6


def test_plan_submission_rejects_stale_resource_event() -> None:
    aggregator = BootstrapAggregator()
    resource = aggregator.event(
        {
            "run_id": "plan-test",
            "rank": 0,
            "kind": "resource_event_recorded",
            "resource": "rank-1",
        }
    )
    rejected = aggregator.event(
        {
            "run_id": "plan-test",
            "rank": 0,
            "kind": "plan_submitted",
            "plan_id": "stale-plan",
            "base_log_seq": 0,
            "base_membership_epoch": 0,
            "base_layout_epoch": 0,
        }
    )
    assert rejected["kind"] == "plan_rejected"
    assert resource["event_id"] in rejected["offending_event_ids"]


def test_plan_submission_ignores_ephemeral_events_and_commits() -> None:
    aggregator = BootstrapAggregator()
    aggregator.event(
        {
            "run_id": "plan-test",
            "rank": 0,
            "kind": "heartbeat",
        }
    )
    prepared = aggregator.event(
        {
            "run_id": "plan-test",
            "rank": 0,
            "kind": "plan_submitted",
            "plan_id": "fresh-plan",
            "base_log_seq": 0,
            "base_membership_epoch": 0,
            "base_layout_epoch": 0,
            "next_layout_epoch": 1,
        }
    )
    assert prepared["kind"] == "plan_prepared"
    staged = aggregator.event(
        {
            "run_id": "plan-test",
            "rank": 0,
            "kind": "plan_ack",
            "plan_id": "fresh-plan",
            "action": "stage",
        }
    )
    assert staged["kind"] == "plan_staged"
    committed = aggregator.event(
        {
            "run_id": "plan-test",
            "rank": 0,
            "kind": "plan_ack",
            "plan_id": "fresh-plan",
            "action": "commit",
        }
    )
    assert committed["kind"] == "plan_committed"
    state = aggregator.state("plan-test")
    assert state["layout_epoch"] == 1
