#!/usr/bin/env python3
"""Summarize artifacts produced by run_fluid_rlc_scavenge_gpu.sbatch."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _event_summary(run_dir: Path) -> dict[str, Any]:
    files = sorted((run_dir / "events").glob("rank_*.jsonl"))
    rows = [row for path in files for row in _load_jsonl(path)]
    by_kind = Counter(str(row.get("kind", "unknown")) for row in rows)
    ranks = sorted({int(row["rank"]) for row in rows if row.get("rank") is not None})
    losses: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.get("kind") == "metric_step" and row.get("loss") is not None:
            losses[str(row.get("rank", "unknown"))].append(float(row["loss"]))
    return {
        "event_files": [str(path) for path in files],
        "event_count": len(rows),
        "event_kinds": dict(sorted(by_kind.items())),
        "ranks": ranks,
        "final_loss_by_rank": {rank: values[-1] for rank, values in sorted(losses.items()) if values},
    }


def _control_summary(run_dir: Path, job_id: str) -> dict[str, Any]:
    store = _load_json(run_dir / "control_store.json") or {}
    job = (store.get("jobs") or {}).get(job_id) or {}
    events = list(job.get("events") or [])
    by_kind = Counter(str(row.get("kind", "unknown")) for row in events)
    return {
        "store": str(run_dir / "control_store.json"),
        "job_id": job_id,
        "epoch": job.get("epoch"),
        "rank_count": len(job.get("ranks") or {}),
        "checkpoint_count": len(job.get("checkpoints") or []),
        "event_count": len(events),
        "event_kinds": dict(sorted(by_kind.items())),
        "last_plan": job.get("last_plan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--exit-code", required=True, type=int)
    parser.add_argument("--job-id", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    env = _load_json(run_dir / "env.json") or {}
    scan = _load_json(run_dir / "scavenge_gpu_scan.json")
    events = _event_summary(run_dir)
    control = _control_summary(run_dir, args.job_id)
    events_path = run_dir / "events_summary.json"
    control_path = run_dir / "control_summary.json"
    summary_path = run_dir / "summary.json"
    events_path.write_text(json.dumps(events, indent=2, sort_keys=True) + "\n")
    control_path.write_text(json.dumps(control, indent=2, sort_keys=True) + "\n")
    summary = {
        "status": "completed" if args.exit_code == 0 else "failed",
        "exit_code": args.exit_code,
        "mode": args.mode,
        "job_id": args.job_id,
        "slurm_job_id": env.get("SLURM_JOB_ID"),
        "slurm_job_nodelist": env.get("SLURM_JOB_NODELIST"),
        "run_dir": str(run_dir),
        "artifacts": {
            "env": str(run_dir / "env.json"),
            "nvidia_smi": str(run_dir / "nvidia-smi.txt"),
            "events_summary": str(events_path),
            "control_summary": str(control_path),
            "summary": str(summary_path),
            "scavenge_gpu_scan": str(run_dir / "scavenge_gpu_scan.json"),
        },
        "events": events,
        "control": control,
        "scavenge_gpu": scan,
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(summary_path)


if __name__ == "__main__":
    main()
