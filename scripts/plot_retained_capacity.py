#!/usr/bin/env python3
"""HANDOFF §18.1 retained-capacity plot.

Reads runs/handoff_validation/retained_capacity.csv and produces a PNG with
one curve per recovery strategy:
    ideal resource loss
    drop whole DP replica
    FluidFT
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="runs/handoff_validation/retained_capacity.csv")
    parser.add_argument("--output", default="runs/handoff_validation/plot_retained_capacity.png")
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"input {input_path} not found")
        return 1
    rows = list(csv.DictReader(input_path.open()))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available — skipping plot, leaving CSV in place")
        return 0

    scenarios = [r["scenario"] for r in rows]
    fluid = [float(r["fluid_retained_capacity"]) for r in rows]
    dp_drop = [float(r["dp_drop_retained_capacity"]) for r in rows]
    ideal = [float(r["ideal_retained_capacity"]) for r in rows]

    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.27
    x = list(range(len(scenarios)))
    ax.bar([xi - width for xi in x], ideal, width, label="ideal one-GPU loss")
    ax.bar(x, fluid, width, label="FluidFT")
    ax.bar([xi + width for xi in x], dp_drop, width, label="DP-drop baseline")
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("retained useful capacity")
    ax.set_title("HANDOFF §18.1 retained capacity under failures")
    ax.set_ylim(0, 1.05)
    ax.axhline(1.0, color="black", linewidth=0.5, linestyle="--")
    ax.legend()
    fig.tight_layout()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
