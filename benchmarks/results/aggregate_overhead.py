"""Aggregate the no-fault overhead trials into a single summary."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--in-dir", required=True)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    in_dir = Path(args.in_dir)
    by_mode: dict[str, list[dict]] = {"plain": [], "fluidft": []}
    for p in sorted(in_dir.glob("trial*_*.json")):
        d = json.loads(p.read_text())
        by_mode[d["mode"]].append(d)
    summary = {}
    for mode, runs in by_mode.items():
        if not runs:
            continue
        medians = [r["median_steady_s"] for r in runs]
        means = [r["mean_steady_s"] for r in runs]
        p99s = [r["p99_steady_s"] for r in runs]
        stdevs = [r["stdev_steady_s"] for r in runs]
        # Final loss across trials (first 12 steps; same data, same seed → identical).
        all_losses = [r["losses"] for r in runs]
        summary[mode] = {
            "n_trials": len(runs),
            "median_step_ms": round(statistics.mean(medians) * 1000, 3),
            "mean_step_ms": round(statistics.mean(means) * 1000, 3),
            "p99_step_ms": round(statistics.mean(p99s) * 1000, 3),
            "stdev_step_ms": round(statistics.mean(stdevs) * 1000, 3),
            "n_steps": len(runs[0]["wall_per_step_s"]),
            "first_step_loss": round(all_losses[0][0], 4) if all_losses else None,
            "last_step_loss": round(all_losses[0][-1], 4) if all_losses else None,
        }
    if "plain" in summary and "fluidft" in summary:
        delta_ms = summary["fluidft"]["median_step_ms"] - summary["plain"]["median_step_ms"]
        overhead_pct = (delta_ms / summary["plain"]["median_step_ms"]) * 100
        summary["overhead"] = {
            "abs_delta_median_ms": round(delta_ms, 3),
            "relative_pct": round(overhead_pct, 3),
        }
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
