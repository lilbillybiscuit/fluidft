"""Chaos test: AbortMonitor + force_shutdown + live_rebuild on a real NCCL world.

This is the validation gate for Item 1 of the v0.2 plan. It spawns an
8-rank NCCL world across all 8 GPUs, has one rank withhold itself from
a collective so the survivors block in NCCL, then drives the survivors
through the full v0.2 recovery path:

    1. control plane gets a ``rank_failed`` event for the dead rank
    2. AbortMonitor calls ``force_shutdown_process_group`` on the world
       group (vendored hook ``torch.distributed._fluidft.force_shutdown_process_group``)
    3. NCCL releases the survivors' collective with a RuntimeError
    4. ``live_rebuild`` constructs a survivor-only NCCL group via
       ``dist.split_group`` (or ``new_group`` fallback)
    5. a fresh ``all_gather`` on the new group succeeds

Per-rank timings (abort latency, rebuild latency, post-rebuild collective)
are written to ``tmp_path`` and checked against an absolute budget.

Skipped when CUDA is unavailable or fewer than 4 GPUs are present.
"""

from __future__ import annotations

import os
import threading
import time

import pytest

torch = pytest.importorskip("torch")
mp = pytest.importorskip("torch.multiprocessing")

if not torch.distributed.is_available():
    pytest.skip("torch.distributed unavailable", allow_module_level=True)
if not torch.cuda.is_available():
    pytest.skip("CUDA unavailable", allow_module_level=True)


_GPU_COUNT = torch.cuda.device_count()
_WORLD = min(8, _GPU_COUNT)


class _FakeControlPlane:
    """Stand-in for the agent's control plane: events appended from any
    thread, ``events_after(seq)`` returns everything past a given seq."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: list[dict] = []
        self._next_seq = 0

    def push(self, event: dict) -> None:
        with self._lock:
            self._next_seq += 1
            self._events.append({**event, "seq": self._next_seq})

    def events_after(self, seq: int) -> list[dict]:
        with self._lock:
            return [e for e in self._events if int(e.get("seq", 0)) > int(seq)]


def _worker(
    rank: int,
    world_size: int,
    port: int,
    victim_rank: int,
    abort_after_s: float,
    results_path: str,
) -> None:
    """One worker process. Joins the NCCL world, runs the chaos sequence,
    writes a per-rank result dict to ``results_path/rank-<r>.json``."""

    import datetime as _dt
    import json
    import torch
    import torch.distributed as dist

    from fluidft.runtime.rendezvous import (
        install_abort_on_rank_failed,
        live_rebuild,
    )

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(port))
    os.environ.setdefault("RANK", str(rank))
    os.environ.setdefault("WORLD_SIZE", str(world_size))

    # Bind the rank to its GPU before init_process_group; PyTorch is
    # picky about this with NCCL.
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    record: dict = {"rank": rank, "victim": victim_rank, "device": str(device)}

    try:
        dist.init_process_group(
            "nccl",
            rank=rank,
            world_size=world_size,
            timeout=_dt.timedelta(seconds=60),  # large; we want the abort to fire long before this
            device_id=device,
        )
        record["init_ok"] = True
    except Exception as exc:
        record["init_ok"] = False
        record["init_error"] = repr(exc)
        with open(os.path.join(results_path, f"rank-{rank}.json"), "w") as h:
            json.dump(record, h)
        return

    if rank == victim_rank:
        # The "dead" rank simulates a stuck/killed peer by skipping the
        # collective entirely. We sleep just past the survivors'
        # recovery window then exit — without calling destroy_process_group,
        # which would crash on the abort-poisoned communicator.
        time.sleep(5.0)
        record["role"] = "victim"
        with open(os.path.join(results_path, f"rank-{rank}.json"), "w") as h:
            json.dump(record, h)
        # Use os._exit to skip atexit handlers (NCCL teardown crashes
        # because the peers have moved on). This mirrors what a real
        # SIGKILL'd peer looks like: the process is just gone.
        os._exit(0)

    record["role"] = "survivor"

    # Survivors: install abort monitor against a fake control plane.
    plane = _FakeControlPlane()
    monitor = install_abort_on_rank_failed(
        plane,
        world_pg_provider=lambda: dist.group.WORLD,
        poll_interval_s=0.02,
    )

    # Schedule the rank_failed event ``abort_after_s`` from now.
    fire_at = time.perf_counter() + abort_after_s

    def _push_rank_failed() -> None:
        delay = max(0.0, fire_at - time.perf_counter())
        time.sleep(delay)
        plane.push({"kind": "rank_failed", "rank": victim_rank})
        record["rank_failed_pushed_at_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    pusher = threading.Thread(target=_push_rank_failed, daemon=True)
    pusher.start()

    # Enter a collective the victim refuses to join. NCCL would normally
    # block until ``timeout`` (60 s above); the abort path should unblock
    # us inside ``abort_after_s`` plus the dispatch latency.
    tensor = torch.zeros(4, device=device) + float(rank)
    out = [torch.zeros(4, device=device) for _ in range(world_size)]
    abort_caught = False
    abort_latency_s = None
    abort_error = None
    try:
        dist.all_gather(out, tensor)
        torch.cuda.synchronize(device)
        record["all_gather_returned_normally"] = True
    except Exception as exc:
        abort_caught = True
        abort_latency_s = time.perf_counter() - t0
        abort_error = repr(exc)[:300]

    record["abort_caught"] = abort_caught
    record["abort_latency_s"] = abort_latency_s
    record["abort_error"] = abort_error

    monitor.shutdown()

    if not abort_caught:
        with open(os.path.join(results_path, f"rank-{rank}.json"), "w") as h:
            json.dump(record, h)
        try:
            dist.destroy_process_group()
        except Exception:
            pass
        return

    # Live rebuild on survivor-only group.
    survivors = tuple(r for r in range(world_size) if r != victim_rank)
    rebuild_t0 = time.perf_counter()
    rebuild_error = None
    rebuild = None
    try:
        rebuild = live_rebuild(
            list(survivors),
            create_gloo=False,  # NCCL-only: gloo would also be valid but we want the NCCL number
            create_nccl=True,
            timeout_s=5.0,
        )
        rebuild_dt = time.perf_counter() - rebuild_t0
        record["rebuild_latency_s"] = rebuild_dt
        record["used_split_group"] = bool(rebuild.used_split_group)
        if rebuild.force_shutdown is not None:
            record["force_shutdown"] = {
                k: rebuild.force_shutdown.get(k)
                for k in ("status", "method", "wall_s")
            }
    except Exception as exc:
        rebuild_error = repr(exc)[:300]
        record["rebuild_latency_s"] = time.perf_counter() - rebuild_t0
        record["rebuild_error"] = rebuild_error

    # Post-rebuild collective: prove the new NCCL group works.
    if rebuild is not None and rebuild.nccl_pg is not None:
        coll_t0 = time.perf_counter()
        try:
            tensor = torch.zeros(4, device=device) + float(rank)
            out = [torch.zeros(4, device=device) for _ in range(len(survivors))]
            dist.all_gather(out, tensor, group=rebuild.nccl_pg)
            torch.cuda.synchronize(device)
            record["post_rebuild_collective_s"] = time.perf_counter() - coll_t0
            record["post_rebuild_ok"] = True
            # Sanity-check the collective produced expected values.
            expected = [float(r) for r in survivors]
            actual = [float(t[0].item()) for t in out]
            record["post_rebuild_values_ok"] = actual == expected
        except Exception as exc:
            record["post_rebuild_ok"] = False
            record["post_rebuild_error"] = repr(exc)[:300]

    with open(os.path.join(results_path, f"rank-{rank}.json"), "w") as h:
        json.dump(record, h)
    # Same os._exit trick: the survivors' NCCL teardown will crash
    # because the abort poisoned the communicator and the rebuild PG
    # wasn't a clean replacement. The recovery already wrote its
    # results — exit cleanly.
    os._exit(0)


def _free_port() -> int:
    import socket

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


@pytest.mark.skipif(_WORLD < 4, reason="needs at least 4 GPUs")
def test_nccl_abort_unblocks_collective_and_rebuild_recovers(tmp_path) -> None:
    """End-to-end on real NCCL: stuck collective -> AbortMonitor fires
    -> rebuild recovers. Uses every available GPU up to 8."""

    world = _WORLD
    victim = world - 1
    port = _free_port()
    abort_after = 1.0  # seconds; well below NCCL timeout

    # Quiet down NCCL's own watchdog so its timeout doesn't race us.
    os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")
    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")

    # Use ``start_processes`` instead of ``spawn`` so a non-zero exit on
    # the victim does not raise. We assert correctness from the per-rank
    # JSON files, not from the spawn context's exit codes.
    ctx = mp.start_processes(
        _worker,
        args=(world, port, victim, abort_after, str(tmp_path)),
        nprocs=world,
        join=False,
    )
    deadline = time.time() + 60.0
    while time.time() < deadline:
        alive = [p for p in ctx.processes if p.is_alive()]
        if not alive:
            break
        time.sleep(0.5)
    for proc in ctx.processes:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=2)

    import json

    records = {}
    for rank in range(world):
        path = tmp_path / f"rank-{rank}.json"
        if not path.exists():
            records[rank] = {"missing": True}
            continue
        records[rank] = json.loads(path.read_text())

    for rank, rec in records.items():
        assert rec.get("init_ok"), f"rank {rank} failed to init: {rec}"

    survivors = [rank for rank in range(world) if rank != victim]

    # Print the matrix so the user can read the actual numbers even if
    # asserts are loose.
    print(f"\n[chaos] world={world}, victim={victim}, abort_after={abort_after}s")
    for rank in sorted(records):
        rec = records[rank]
        print(
            f"  rank {rank:2d} ({rec.get('role','?'):8s}): "
            f"abort={rec.get('abort_latency_s')} "
            f"rebuild={rec.get('rebuild_latency_s')} "
            f"split={rec.get('used_split_group')} "
            f"shutdown={rec.get('force_shutdown')} "
            f"post={rec.get('post_rebuild_collective_s')} ok={rec.get('post_rebuild_ok')}"
        )

    # Property 1: every survivor's all_gather raised.
    for rank in survivors:
        rec = records[rank]
        assert rec.get("abort_caught"), f"rank {rank} did not catch the abort: {rec}"

    # Property 2: abort fired within abort_after + budget.
    abort_budget_s = abort_after + 2.0
    for rank in survivors:
        latency = float(records[rank]["abort_latency_s"])
        assert latency < abort_budget_s, (
            f"rank {rank} abort latency {latency:.3f}s exceeds {abort_budget_s:.1f}s budget"
        )

    # Property 3: rebuild succeeded.
    for rank in survivors:
        rec = records[rank]
        assert "rebuild_error" not in rec, (
            f"rank {rank} rebuild failed: {rec.get('rebuild_error')}"
        )

    # Property 4: post-rebuild collective ran and produced correct values.
    for rank in survivors:
        rec = records[rank]
        assert rec.get("post_rebuild_ok") is True, (
            f"rank {rank} post-rebuild collective failed: {rec}"
        )
        assert rec.get("post_rebuild_values_ok") is True, (
            f"rank {rank} post-rebuild values mismatch: {rec}"
        )
