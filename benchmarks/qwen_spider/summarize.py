"""Summarise benchmarks/qwen_spider results into a single Markdown table."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def load_steps(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarise(out_dir: Path) -> str:
    rows = []
    for jsonl in sorted(out_dir.glob("*.jsonl")):
        steps = load_steps(jsonl)
        if not steps:
            continue
        scenario = jsonl.stem
        first = steps[0]
        last = steps[-1]
        steady = [s for s in steps if s["step"] > 0]
        med_dt = sorted(s["seconds"] for s in steady)[len(steady) // 2] if steady else 0.0
        recovered = [s for s in steps if s.get("note")]
        rec_step = recovered[0]["step"] if recovered else None
        rec_note = recovered[0]["note"] if recovered else ""
        loss_pre = next((s["loss"] for s in reversed(steps) if (rec_step is None or s["step"] < rec_step)), float("nan"))
        loss_post = next((s["loss"] for s in steps if (rec_step is not None and s["step"] >= rec_step)), float("nan"))
        rows.append(
            {
                "scenario": scenario,
                "steps": len(steps),
                "loss_first": first["loss"],
                "loss_last": last["loss"],
                "loss_pre_fault": loss_pre,
                "loss_post_fault": loss_post,
                "median_step_ms": med_dt * 1000,
                "recovered_at_step": rec_step,
                "recovery_note": rec_note,
            }
        )

    headers = ["scenario", "steps", "loss_first", "loss_last", "loss_pre_fault",
               "loss_post_fault", "median_step_ms", "recovered_at_step", "recovery_note"]
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r[h]) for h in headers) + " |")
    return "\n".join(lines)


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.3f}"
    if v is None:
        return "-"
    return str(v)


if __name__ == "__main__":
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "benchmarks/qwen_spider/results")
    print(summarise(out_dir))
