"""External-SIGKILL recovery sweep across DP/TP shapes.

Spawns a fresh world per (dp, tp) configuration. Inside each world:

    1. every rank initializes NCCL and joins the right sub-mesh
    2. each survivor installs:
         - a PID monitor against the victim's pid (100 ms cadence,
           mimicking what fluidft.runtime.agent does in a real run)
         - the v0.2 AbortMonitor against a local fake control plane
    3. parent process SIGKILLs the victim worker after a short warmup
    4. each survivor records per-stage timestamps:
         - t_kill            (parent writes after os.kill returned)
         - t_kill_seen       (PID monitor's first Z/X observation)
         - t_event_pushed    (rank_failed pushed to fake control plane)
         - t_abort_called    (force_shutdown_process_group entered)
         - t_abort_returned  (force_shutdown returned)
         - t_collective_raised (all_gather raised the abort error)
         - t_rebuild_done    (live_rebuild returned with a new group)
         - t_first_coll_done (first all_gather on the new group returned)
    5. results are aggregated into runs/recovery_sweep/<config>/rank-N.json
       and a single stacked bar chart at runs/recovery_sweep/timeline.png

Usage:
    .venv/bin/python scripts/run_recovery_sweep.py [--repeat N] [--out DIR]
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# Make the project importable when invoked from scripts/.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from fluidft.runtime.rendezvous import (  # noqa: E402
    install_abort_on_rank_failed,
    live_rebuild,
)


def _free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


class _FakeControlPlane:
    """Stand-in for the agent's control plane. Threadsafe."""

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


def _pid_alive_zombie(pid: int) -> tuple[bool, bool]:
    """Return (alive, is_zombie)."""

    try:
        with open(f"/proc/{pid}/status") as h:
            for line in h:
                if line.startswith("State:"):
                    state = line.split(":", 1)[1].strip().split()[0]
                    if state in ("Z", "X"):
                        return False, True
                    return True, False
    except FileNotFoundError:
        return False, False
    return True, False


def _start_pid_monitor(
    victim_pid: int,
    plane: _FakeControlPlane,
    record: dict,
    poll_interval_s: float = 0.1,
) -> threading.Event:
    """Daemon thread that polls victim_pid; pushes rank_failed on first Z/X."""

    stop = threading.Event()

    def loop() -> None:
        seen_at = None
        while not stop.is_set():
            alive, is_zombie = _pid_alive_zombie(victim_pid)
            if not alive or is_zombie:
                seen_at = time.perf_counter()
                record["t_kill_seen"] = seen_at
                plane.push({"kind": "rank_failed", "rank": record["victim_rank"], "pid": victim_pid})
                record["t_event_pushed"] = time.perf_counter()
                return
            stop.wait(poll_interval_s)

    threading.Thread(target=loop, daemon=True).start()
    return stop


def _build_mesh(world_size: int, dp: int, tp: int) -> dict:
    """Return the rank's place in a (dp, tp) mesh (no PP for this sweep)."""

    rank = int(os.environ["RANK"])
    assert dp * tp == world_size, f"dp*tp={dp*tp} world={world_size}"
    dp_idx = rank // tp
    tp_idx = rank % tp
    return {"dp_idx": dp_idx, "tp_idx": tp_idx}


def _make_dp_groups(world_size: int, dp: int, tp: int) -> dict:
    """Build TP and DP subgroups deterministically. Returns the local dp/tp groups."""

    rank = int(os.environ["RANK"])
    dp_idx = rank // tp
    tp_idx = rank % tp

    # TP groups: ranks within the same dp_idx form a TP group.
    tp_groups = []
    for d in range(dp):
        members = [d * tp + t for t in range(tp)]
        tp_groups.append(dist.new_group(ranks=members) if tp > 1 else None)

    # DP groups: ranks at the same tp_idx across all dp form a DP group.
    dp_groups = []
    for t in range(tp):
        members = [d * tp + t for d in range(dp)]
        dp_groups.append(dist.new_group(ranks=members) if dp > 1 else None)

    return {
        "tp_group": tp_groups[dp_idx] if tp > 1 else None,
        "dp_group": dp_groups[tp_idx] if dp > 1 else None,
        "dp_idx": dp_idx,
        "tp_idx": tp_idx,
    }


def _worker(
    rank: int,
    world_size: int,
    port: int,
    config_name: str,
    dp: int,
    tp: int,
    victim_rank: int,
    parent_pid: int,
    ready_dir: str,
    results_dir: str,
) -> None:
    """One worker. Joins the world, runs the chaos sequence, writes JSON."""

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(port))
    os.environ.setdefault("RANK", str(rank))
    os.environ.setdefault("WORLD_SIZE", str(world_size))

    record: dict[str, Any] = {
        "rank": rank,
        "victim_rank": victim_rank,
        "config": config_name,
        "dp": dp,
        "tp": tp,
        "pid": os.getpid(),
        "world_size": world_size,
    }

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    # Phase 0: init
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=world_size,
        timeout=_dt.timedelta(seconds=120),
        device_id=device,
    )

    # Phase 0.5: build subgroups
    grouping = _make_dp_groups(world_size, dp, tp)
    record["dp_idx"] = grouping["dp_idx"]
    record["tp_idx"] = grouping["tp_idx"]

    # No warmup. The chaotic collective is the first kernel-level NCCL
    # call, so the victim's death cannot be hidden by cached peer-memory
    # mappings from a prior collective.

    # Each rank announces "ready" to the parent so the parent knows when
    # to send the kill.
    ready_path = Path(ready_dir) / f"rank-{rank}.ready"
    ready_path.write_text(str(record["pid"]))

    if rank == victim_rank:
        # Wait for the parent to send SIGKILL. The "kill_now" file is
        # the trigger. We write our own ack first so the parent has our pid.
        # Sit in a tight loop so the kill lands quickly.
        while True:
            time.sleep(0.05)
        # Unreachable.

    # Survivors: install AbortMonitor + PID monitor.
    plane = _FakeControlPlane()
    monitor = install_abort_on_rank_failed(
        plane,
        world_pg_provider=lambda: dist.group.WORLD,
        poll_interval_s=0.02,
    )

    # Find victim's pid from the ready file.
    victim_ready = Path(ready_dir) / f"rank-{victim_rank}.ready"
    while not victim_ready.exists():
        time.sleep(0.01)
    victim_pid = int(victim_ready.read_text().strip())
    record["victim_pid"] = victim_pid

    pid_stop = _start_pid_monitor(victim_pid, plane, record, poll_interval_s=0.1)

    # Wait for the parent to write t_kill so we can correlate.
    kill_file = Path(ready_dir) / "kill.t"
    while not kill_file.exists():
        time.sleep(0.005)
    # Read kill timestamp (parent's perf_counter). Note: we live in a
    # different process, so we cannot directly compare perf_counter
    # values. The parent writes time.time() (epoch wall clock) which is
    # comparable across processes.
    parent_kill_t = float(kill_file.read_text().strip())
    record["t_kill_wall"] = parent_kill_t

    # Now enter the next collective. The victim is dead; the survivors
    # block until the AbortMonitor fires force_shutdown.
    enter_t = time.perf_counter()
    record["t_collective_enter"] = enter_t
    record["t_collective_enter_wall"] = time.time()

    # 256 MB tensor: large enough that NCCL has to do real ring/tree
    # communication and cannot complete from a cached buffer.
    chaos_numel = 64 * 1024 * 1024  # 64 M floats = 256 MB
    tensor = torch.full((chaos_numel,), float(rank), device=device)
    abort_caught = False
    abort_error = None
    try:
        # all_reduce will block until every rank has contributed.
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize(device)
        record["all_gather_returned_normally"] = True
    except Exception as exc:
        abort_caught = True
        abort_error = repr(exc)[:300]
        record["t_collective_raised"] = time.perf_counter()
        record["t_collective_raised_wall"] = time.time()

    record["abort_caught"] = abort_caught
    record["abort_error"] = abort_error
    monitor.shutdown()
    pid_stop.set()

    if not abort_caught:
        with open(os.path.join(results_dir, f"rank-{rank}.json"), "w") as h:
            json.dump(record, h)
        os._exit(0)

    # Live rebuild on survivor-only NCCL group.
    survivors = tuple(r for r in range(world_size) if r != victim_rank)
    rebuild_t0 = time.perf_counter()
    rebuild = live_rebuild(
        list(survivors),
        create_gloo=False,
        create_nccl=True,
        timeout_s=5.0,
    )
    record["t_rebuild_done"] = time.perf_counter()
    record["used_split_group"] = bool(rebuild.used_split_group)
    record["force_shutdown"] = (
        None if rebuild.force_shutdown is None
        else {k: rebuild.force_shutdown.get(k) for k in ("status", "method", "wall_s")}
    )

    # First post-rebuild collective. This is the NCCL warmup on the new
    # group, plus a small all_reduce to confirm the comm actually works.
    coll_t0 = time.perf_counter()
    if rebuild.nccl_pg is not None:
        first = torch.full((1024,), float(rank), device=device)
        dist.all_reduce(first, op=dist.ReduceOp.SUM, group=rebuild.nccl_pg)
        torch.cuda.synchronize(device)
        record["t_first_coll_done"] = time.perf_counter()
        record["post_rebuild_ok"] = True
        # Sanity: the sum should be sum of survivor ranks.
        expected = float(sum(survivors))
        actual = float(first[0].item())
        record["post_rebuild_values_ok"] = abs(actual - expected) < 1e-3

    with open(os.path.join(results_dir, f"rank-{rank}.json"), "w") as h:
        json.dump(record, h)
    os._exit(0)


def _run_one_config(
    config_name: str,
    dp: int,
    tp: int,
    out_dir: Path,
    repeat_idx: int,
) -> dict[str, Any]:
    """Run one (dp, tp) configuration once and return the per-rank records."""

    world_size = dp * tp
    if world_size > torch.cuda.device_count():
        return {"skipped": "not enough GPUs"}
    if world_size < 2:
        return {"skipped": "world too small"}

    port = _free_port()
    victim_rank = world_size - 1
    parent_pid = os.getpid()

    config_dir = out_dir / f"{config_name}_run{repeat_idx}"
    if config_dir.exists():
        import shutil

        shutil.rmtree(config_dir)
    config_dir.mkdir(parents=True)
    ready_dir = config_dir / "ready"
    ready_dir.mkdir()
    results_dir = config_dir / "results"
    results_dir.mkdir()

    print(f"[sweep] {config_name} run {repeat_idx}: world={world_size} dp={dp} tp={tp} victim={victim_rank} port={port}")

    ctx = mp.start_processes(
        _worker,
        args=(world_size, port, config_name, dp, tp, victim_rank, parent_pid,
              str(ready_dir), str(results_dir)),
        nprocs=world_size,
        join=False,
    )

    # Wait for every rank to write its ready file.
    deadline = time.time() + 60
    ready_pids: dict[int, int] = {}
    while time.time() < deadline and len(ready_pids) < world_size:
        for rank in range(world_size):
            if rank in ready_pids:
                continue
            f = ready_dir / f"rank-{rank}.ready"
            if f.exists():
                ready_pids[rank] = int(f.read_text().strip())
        time.sleep(0.05)
    if len(ready_pids) < world_size:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
        return {"error": f"only {len(ready_pids)}/{world_size} ranks ready"}

    # Send the SIGKILL. Record the wall-clock time so survivors can
    # compute kill -> recovered.
    victim_pid = ready_pids[victim_rank]
    time.sleep(0.5)  # let warmup collective complete
    kill_wall = time.time()
    os.kill(victim_pid, signal.SIGKILL)
    (ready_dir / "kill.t").write_text(f"{kill_wall:.6f}")
    print(f"[sweep] SIGKILL victim pid={victim_pid} at wall={kill_wall:.3f}")

    # Wait for survivors to write their results, or 60 s timeout.
    deadline = time.time() + 60
    while time.time() < deadline:
        alive = [p for p in ctx.processes if p.is_alive()]
        if not alive:
            break
        time.sleep(0.5)
    for proc in ctx.processes:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=2)

    records: list[dict] = []
    for rank in range(world_size):
        path = results_dir / f"rank-{rank}.json"
        if not path.exists():
            records.append({"rank": rank, "missing": True})
            continue
        records.append(json.loads(path.read_text()))
    return {"config": config_name, "dp": dp, "tp": tp, "world": world_size,
            "victim": victim_rank, "kill_wall": kill_wall, "records": records}


def _stage_breakdown(records: list[dict], kill_wall: float) -> dict[str, list[float]]:
    """Compute per-stage durations (ms) across all survivor records."""

    survivors = [r for r in records if r.get("rank") != r.get("victim_rank") and r.get("abort_caught")]
    durations: dict[str, list[float]] = {
        "detection_ms": [],         # kill -> PID monitor sees Z/X
        "dispatch_ms": [],          # PID monitor -> rank_failed event
        "abort_ms": [],             # event -> collective raises (force_shutdown call + NCCL bubble)
        "rebuild_ms": [],           # collective raised -> live_rebuild done
        "first_coll_ms": [],        # rebuild done -> first all_gather done
    }
    for r in survivors:
        kill_seen = r.get("t_kill_seen")
        ev_pushed = r.get("t_event_pushed")
        coll_raised = r.get("t_collective_raised")
        rebuild_done = r.get("t_rebuild_done")
        first_done = r.get("t_first_coll_done")
        # Detection uses wall-clock comparison (kill_wall is wall-clock,
        # kill_seen is perf_counter; they live in different processes).
        # We approximate detection latency by reading t_collective_raised_wall - kill_wall
        # and subtracting the in-process intervals.
        coll_raised_wall = r.get("t_collective_raised_wall")
        if coll_raised_wall is not None:
            total_wall = (coll_raised_wall - kill_wall) * 1000.0
        else:
            total_wall = None
        if (
            kill_seen is not None and ev_pushed is not None and coll_raised is not None
            and rebuild_done is not None and first_done is not None
        ):
            durations["detection_ms"].append(max(0.0, total_wall - (rebuild_done - kill_seen) * 1000.0)
                                              if total_wall else 0.0)
            durations["dispatch_ms"].append((ev_pushed - kill_seen) * 1000.0)
            durations["abort_ms"].append((coll_raised - ev_pushed) * 1000.0)
            durations["rebuild_ms"].append((rebuild_done - coll_raised) * 1000.0)
            durations["first_coll_ms"].append((first_done - rebuild_done) * 1000.0)
    return durations


def _summarize(results: list[dict]) -> list[dict]:
    """Take per-config result dicts, return rows for plotting / table."""

    out = []
    for entry in results:
        if "error" in entry or "skipped" in entry:
            out.append({"config": entry.get("config", "?"), "skipped": True, **entry})
            continue
        breakdown = _stage_breakdown(entry["records"], entry["kill_wall"])
        median = {k: (sorted(v)[len(v) // 2] if v else None) for k, v in breakdown.items()}
        out.append({
            "config": entry["config"],
            "dp": entry["dp"],
            "tp": entry["tp"],
            "world": entry["world"],
            "median": median,
            "all": breakdown,
            "victim": entry["victim"],
            "n_survivors": sum(1 for r in entry["records"] if r.get("abort_caught")),
        })
    return out


def _make_chart(rows: list[dict], path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print(f"[sweep] matplotlib unavailable; skipping chart")
        return

    rows = [r for r in rows if not r.get("skipped")]
    if not rows:
        print("[sweep] no rows to chart")
        return

    stages = ["detection_ms", "dispatch_ms", "abort_ms", "rebuild_ms", "first_coll_ms"]
    labels = ["detection", "event dispatch", "abort + NCCL bubble", "live_rebuild", "first collective"]
    colors = ["#4878D0", "#EE854A", "#6ACC64", "#D65F5F", "#956CB4"]

    config_labels = [r["config"] for r in rows]
    medians = {stage: [r["median"][stage] or 0.0 for r in rows] for stage in stages}

    fig, ax = plt.subplots(figsize=(max(7, 1.5 * len(rows)), 5))
    bottom = [0.0] * len(rows)
    for stage, label, color in zip(stages, labels, colors):
        values = medians[stage]
        ax.bar(config_labels, values, bottom=bottom, label=label, color=color)
        bottom = [b + v for b, v in zip(bottom, values)]
    ax.set_ylabel("recovery time (ms)")
    ax.set_title(
        "Recovery time by stage, median across survivors\n"
        "real SIGKILL on the last rank in an 8-GPU NCCL world"
    )
    ax.legend(loc="upper left")
    for i, total in enumerate(bottom):
        ax.text(i, total + max(bottom) * 0.02, f"{total:.0f} ms", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f"[sweep] chart written to {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=1, help="repeats per config")
    parser.add_argument("--out", type=Path, default=Path("runs/recovery_sweep"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    # Configurations: world=8 only.
    configs = [
        ("DP8",       8, 1),
        ("DP4_TP2",   4, 2),
        ("DP2_TP4",   2, 4),
        ("TP8",       1, 8),
    ]

    raw_results: list[dict] = []
    for name, dp, tp in configs:
        for r in range(args.repeat):
            entry = _run_one_config(name, dp, tp, args.out, r)
            raw_results.append(entry)

    summary = _summarize(raw_results)
    summary_path = args.out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=float))
    print(f"[sweep] summary at {summary_path}")
    print()
    print(f"{'config':<10s} {'world':>6s} {'detection':>10s} {'dispatch':>10s} {'abort':>10s} {'rebuild':>10s} {'first_coll':>10s} {'total':>10s}")
    for row in summary:
        if row.get("skipped"):
            print(f"{row['config']:<10s} (skipped)")
            continue
        m = row["median"]
        total = sum((m.get(k) or 0.0) for k in ("detection_ms", "dispatch_ms", "abort_ms", "rebuild_ms", "first_coll_ms"))
        print(
            f"{row['config']:<10s} {row['world']:>6d} "
            f"{m.get('detection_ms') or 0:>10.1f} "
            f"{m.get('dispatch_ms') or 0:>10.1f} "
            f"{m.get('abort_ms') or 0:>10.1f} "
            f"{m.get('rebuild_ms') or 0:>10.1f} "
            f"{m.get('first_coll_ms') or 0:>10.1f} "
            f"{total:>10.1f}"
        )
    chart_path = args.out / "timeline.png"
    _make_chart(summary, chart_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
