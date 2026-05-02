#!/usr/bin/env python3
"""HANDOFF §17.13 scale plots: planner latency vs cluster size, mechanism mix."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="runs/scale_simulation")
    parser.add_argument("--output-dir", default="runs/scale_simulation")
    args = parser.parse_args(argv)

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader((input_dir / "scale_summary.csv").open()))
    if not rows:
        print("no rows")
        return 1

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available")
        return 0

    # Aggregate by size (mean + max planner latency)
    by_size = defaultdict(list)
    for row in rows:
        by_size[int(row["size"])].append(float(row["planner_latency_ms"]))
    sizes = sorted(by_size.keys())
    means = [sum(by_size[s]) / len(by_size[s]) for s in sizes]
    maxes = [max(by_size[s]) for s in sizes]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(sizes, means, "o-", label="mean planner latency (ms)")
    ax.loglog(sizes, maxes, "s--", label="max planner latency (ms)")
    ax.set_xlabel("cluster size (devices)")
    ax.set_ylabel("planner latency (ms)")
    ax.set_title("HANDOFF §17.13 planner latency vs scale")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = output_dir / "plot_scale_planner_latency.png"
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")

    # Mechanism frequency stacked bars
    overview = json.loads((input_dir / "overview.json").read_text())
    freqs = overview["mechanism_frequencies"]
    mechs = sorted({m for d in freqs.values() for m in d})
    sizes_str = sorted(freqs.keys(), key=lambda s: int(s))
    bottoms = [0] * len(sizes_str)
    fig, ax = plt.subplots(figsize=(9, 5))
    for mech in mechs:
        counts = [freqs[s].get(mech, 0) for s in sizes_str]
        ax.bar(sizes_str, counts, label=mech, bottom=bottoms)
        bottoms = [b + c for b, c in zip(bottoms, counts)]
    ax.set_xlabel("cluster size")
    ax.set_ylabel("# scenarios")
    ax.set_title("HANDOFF §17.13 selected mechanism frequency by scale")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out2 = output_dir / "plot_scale_mechanism_freq.png"
    fig.savefig(out2, dpi=120)
    print(f"wrote {out2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
