#!/usr/bin/env python3
"""Aggregate runs/exp_*/<jobid>/{summary,aggregate}.json into runs/HANDOFF_VALIDATION.md.

Run after GPU experiments complete. Updates the validation report's "Reference
to live runs" table with fresh job statuses and headline numbers.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def _scan(experiment_dir: Path) -> list[dict]:
    rows: list[dict] = []
    if not experiment_dir.exists():
        return rows
    for sub in sorted(experiment_dir.iterdir()):
        if not sub.is_dir():
            continue
        out: dict = {"experiment_dir": str(sub), "job_id": sub.name}
        for fname in ("summary.json", "aggregate.json"):
            f = sub / fname
            if f.exists():
                try:
                    out[fname] = json.loads(f.read_text())
                except Exception:
                    pass
        rows.append(out)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--out", default="runs/HANDOFF_VALIDATION_RUNS.md")
    args = parser.parse_args(argv)

    root = Path(args.root)
    sections = []
    for exp_id, name in [
        ("exp_01", "§17.4 No-fault overhead"),
        ("exp_02", "§17.5 Degraded replica"),
        ("exp_03", "§17.6 DP replica failure"),
        ("exp_04", "§17.7 TP rank failure (central)"),
        ("exp_05", "§17.8 State availability"),
        ("exp_06", "§17.9 Topology-bad spare"),
        ("exp_07", "§17.10 Multiple faults"),
        ("exp_08", "§17.11 Join admission"),
        ("exp_09", "§17.12 Checkpoint RPO/RTO"),
    ]:
        runs_root = root / "runs" / exp_id
        rows = _scan(runs_root)
        sections.append({"experiment": exp_id, "name": name, "runs": rows})

    qwen_runs = _scan(root / "runs" / "qwen_1_5b")
    handoff_sim = root / "runs" / "handoff_validation" / "summary.json"

    out = root / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# HANDOFF Live Run Status\n"]
    if handoff_sim.exists():
        sim_data = json.loads(handoff_sim.read_text())
        lines.append("## Simulator headlines (from runs/handoff_validation/summary.json)\n")
        lines.append("```json")
        lines.append(json.dumps(sim_data.get("headlines", {}), indent=2, sort_keys=True))
        lines.append("```\n")

    lines.append("## Qwen 1.5B GPU runs\n")
    lines.append("| Job ID | Steps | Final loss | Restored | DTensors |")
    lines.append("|---|---:|---:|---|---:|")
    for r in qwen_runs:
        s = r.get("summary.json", {}) or {}
        steps = s.get("steps", "?")
        losses = s.get("losses") or [None]
        last_loss = f"{losses[-1]:.4f}" if (losses and losses[-1] is not None) else "—"
        restored = s.get("restored_checkpoint") or "—"
        dt = (s.get("fluidft", {}) or {}).get("qwen_dtensor_count", "—")
        lines.append(f"| {r['job_id']} | {steps} | {last_loss} | {restored} | {dt} |")

    lines.append("\n## Per-experiment GPU runs\n")
    for sect in sections:
        lines.append(f"### {sect['name']}")
        if not sect["runs"]:
            lines.append("_No GPU run results yet._\n")
            continue
        for r in sect["runs"]:
            lines.append(f"- `{r['experiment_dir']}`")
            for fname in ("aggregate.json", "summary.json"):
                blob = r.get(fname)
                if blob:
                    lines.append(f"  - `{fname}` excerpt:")
                    summary_keys = sorted(set(blob.keys()) - {"env", "shard_maps"})[:8]
                    excerpt = {k: blob[k] for k in summary_keys}
                    lines.append("    ```json")
                    lines.append("    " + json.dumps(excerpt, indent=2, sort_keys=True).replace("\n", "\n    "))
                    lines.append("    ```")
        lines.append("")
    out.write_text("\n".join(lines))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
