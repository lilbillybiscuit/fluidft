#!/usr/bin/env python3
"""Summarize a Qwen 1.5B FluidFT validation run directory."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists() or not path.read_text().strip():
        return {}
    return json.loads(path.read_text())


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def summarize(run_dir: str | Path) -> dict[str, Any]:
    root = Path(run_dir)
    summary = _load_json(root / "summary.json")
    control = _load_json(root / "control_store.json")
    injector = _load_jsonl(root / "external_injector.jsonl")
    env = _load_json(root / "env.json")
    checkpoints = _load_json(root / "checkpoints" / "registry.json").get("records", [])
    jobs = control.get("jobs", {})
    job_id = summary.get("job_id") or env.get("FLUID_JOB_ID")
    job = jobs.get(str(job_id), {}) if job_id is not None else {}
    if not job and jobs:
        job = next((item for key, item in jobs.items() if key != "bootstrap"), next(iter(jobs.values()), {}))
    events = job.get("events", [])
    losses = list(summary.get("losses", []))
    steps = int(summary.get("steps", 0) or 0)
    start_step = int(summary.get("start_step", 0) or 0)
    committed = [item for item in checkpoints if item.get("status") == "committed"]
    fault_events = [
        item
        for item in events
        if str(item.get("kind", "")).startswith("external_sigkill") or item.get("kind") == "loss"
    ]
    last_plan = job.get("last_plan") or _reconstruct_plan(summary, checkpoints, events)
    return {
        "run_dir": str(root),
        "job_id": job_id,
        "slurm_job_id": env.get("SLURM_JOB_ID"),
        "model": summary.get("model"),
        "dataset": summary.get("dataset", {}),
        "world_size": summary.get("world_size"),
        "parallelism": summary.get("parallelism", {}),
        "steps": steps,
        "start_step": start_step,
        "completed_steps": len(losses),
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "restored_checkpoint": summary.get("restored_checkpoint"),
        "checkpoint_count": len(checkpoints),
        "committed_checkpoint_count": len(committed),
        "fault_event_count": len(fault_events),
        "external_injector_events": injector,
        "last_plan": last_plan,
        "fluidft": summary.get("fluidft", {}),
        "known_blockers": _known_blockers(root, summary),
    }


def write_outputs(payload: dict[str, Any], out_dir: str | Path | None = None) -> dict[str, str]:
    root = Path(out_dir) if out_dir else Path(payload["run_dir"])
    root.mkdir(parents=True, exist_ok=True)
    json_path = root / "qwen_1_5b_validation_summary.json"
    csv_path = root / "qwen_1_5b_validation_summary.csv"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    flat = {
        "run_dir": payload["run_dir"],
        "job_id": payload.get("job_id"),
        "slurm_job_id": payload.get("slurm_job_id"),
        "model": payload.get("model"),
        "world_size": payload.get("world_size"),
        "dp": payload.get("parallelism", {}).get("dp"),
        "tp": payload.get("parallelism", {}).get("tp"),
        "steps": payload.get("steps"),
        "start_step": payload.get("start_step"),
        "completed_steps": payload.get("completed_steps"),
        "initial_loss": payload.get("initial_loss"),
        "final_loss": payload.get("final_loss"),
        "restored_checkpoint": payload.get("restored_checkpoint"),
        "checkpoint_count": payload.get("checkpoint_count"),
        "committed_checkpoint_count": payload.get("committed_checkpoint_count"),
        "fault_event_count": payload.get("fault_event_count"),
        "known_blockers": "; ".join(payload.get("known_blockers", ())),
    }
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat))
        writer.writeheader()
        writer.writerow(flat)
    return {"json": str(json_path), "csv": str(csv_path)}


def _known_blockers(root: Path, summary: dict[str, Any]) -> list[str]:
    blockers = []
    err_paths = sorted(root.glob("*.err"))
    err_text = "\n".join(path.read_text(errors="ignore") for path in err_paths if path.exists())
    if "no kernel image is available for execution on the device" in err_text:
        blockers.append("installed PyTorch build does not support this GPU compute capability")
    parallelism = summary.get("parallelism", {})
    if int(parallelism.get("dp", 0) or 0) < 2:
        blockers.append("run does not satisfy FluidFT validation minimum of dp>=2")
    if int(parallelism.get("tp", 1) or 1) > 1 and not summary.get("fluidft", {}).get("qwen_tp", {}).get("enabled"):
        blockers.append("requested tp>1 but Qwen tensor parallelism did not enable")
    return blockers


def _reconstruct_plan(summary: dict[str, Any], checkpoints: list[dict[str, Any]], events: list[dict[str, Any]]) -> dict[str, Any] | None:
    loss = next((item for item in events if item.get("kind") == "loss"), None)
    if loss is None:
        return None
    try:
        import fluidft as fluid

        policy = fluid.RecoveryPolicy(allow=[fluid.Allow.RestoreCheckpoint])
        state = fluid.simple_dp_state(int(summary.get("world_size", 1) or 1), policy=policy)
        records = tuple(
            fluid.CheckpointRecord(
                id=str(item["id"]),
                path=str(item.get("path", item["id"])),
                step=int(item.get("step", 0)),
                epoch=int(item.get("epoch", 0)),
                status=fluid.CheckpointStatus(str(item.get("status", "requested"))),
            )
            for item in checkpoints
        )
        from dataclasses import replace

        state = replace(state, checkpoints=fluid.CheckpointRegistry(records))
        decision = fluid.recover(state, fluid.ResourceEvent.loss(str(loss.get("rank", 0))), policy=policy)
        payload = decision.as_dict()
        payload["reconstructed"] = True
        return payload
    except Exception as exc:
        return {"reconstructed": False, "error": repr(exc)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    payload = summarize(args.run_dir)
    paths = write_outputs(payload, args.out_dir)
    print(json.dumps(paths, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
