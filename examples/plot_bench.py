"""Generate plots from recovery_bench JSON output.

Usage:
    python examples/plot_bench.py runs/recovery_bench_*.json
    python examples/plot_bench.py --latest

Produces in runs/plots/:
    - recovery_latency.png    : bar chart, recovery_ms by strategy
    - latency_breakdown.png   : stacked bar of per-stage timings
    - loss_curves.png         : loss vs step for all strategies overlaid
    - bench_table.md          : markdown summary table
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


STAGE_KEYS = [
    ("quiesce_ms_median",      "quiesce"),
    ("rebuild_pg_ms_median",   "split_group"),
    ("pg_reinit_ms_median",    "pg re-init"),
    ("ckpt_load_ms_median",    "ckpt load"),
    ("redistribute_ms_median", "DTensor redist"),
    ("migrate_opt_ms_median",  "MigrateOpt"),
]


def _load(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def _resolve_inputs(args) -> list[str]:
    if args.latest:
        candidates = sorted(glob.glob("runs/recovery_bench_*.json"))
        if not candidates:
            raise SystemExit("no runs/recovery_bench_*.json found")
        return [candidates[-1]]
    if args.inputs:
        return args.inputs
    raise SystemExit("provide --latest or pass JSON paths")


def plot_recovery_latency(blob, out_path: str) -> None:
    res = blob["results"]
    strategies = list(res.keys())
    medians = [res[s]["summary"]["recovery_ms_median"] for s in strategies]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(strategies, medians,
                  color=["#d9534f", "#f0ad4e", "#5cb85c"][:len(strategies)])
    ax.set_ylabel("Recovery wall-clock (ms, median)")
    ax.set_title("DP-rank loss recovery latency")
    for b, v in zip(bars, medians):
        ax.text(b.get_x() + b.get_width() / 2, v + 5, f"{v:.1f}",
                ha="center", fontweight="bold")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_latency_breakdown(blob, out_path: str) -> None:
    res = blob["results"]
    strategies = list(res.keys())
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bottoms = [0.0] * len(strategies)
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    for (key, label), color in zip(STAGE_KEYS, palette):
        vals = [res[s]["summary"].get(key, 0.0) for s in strategies]
        ax.bar(strategies, vals, bottom=bottoms, label=label, color=color)
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    ax.set_ylabel("Per-stage time (ms, median across survivors)")
    ax.set_title("Recovery latency breakdown")
    ax.legend(loc="upper right", fontsize=9)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_loss_curves(blob, out_path: str) -> None:
    res = blob["results"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for s, info in res.items():
        survivors = [r for r in info["per_rank"] if r["ok"] and not r["dropped"]]
        if not survivors:
            continue
        # Use rank 0's loss curve as the canonical trace for plotting.
        r0 = survivors[0]
        before = r0["losses_before"]
        after = r0["losses_after"]
        kill = blob["hyperparams"]["kill_step"]
        steps_before = list(range(len(before)))
        steps_after = list(range(kill, kill + len(after)))
        ax.plot(steps_before + steps_after, before + after, label=s, linewidth=1.6)
    ax.axvline(blob["hyperparams"]["kill_step"], color="k", linestyle="--",
               alpha=0.6, label=f"kill (step {blob['hyperparams']['kill_step']})")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Per-step loss (rank 0)")
    ax.set_title("Loss continuity across recovery")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_yscale("log")
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def write_markdown_table(blob, out_path: str) -> None:
    res = blob["results"]
    rows = []
    rows.append("| strategy | recovery_ms (med) | min | max | steps_lost | "
                "loss_after | world_after | rebuilt_opt |")
    rows.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for s, info in res.items():
        sm = info["summary"]
        if not sm or sm.get("survivors", 0) == 0:
            rows.append(f"| {s} | -- | -- | -- | -- | -- | -- | -- |")
            continue
        rows.append(
            f"| `{s}` | {sm['recovery_ms_median']:.1f} | "
            f"{sm['recovery_ms_min']:.1f} | {sm['recovery_ms_max']:.1f} | "
            f"{sm['steps_lost']} | {sm['loss_first_after_mean']:.4f} | "
            f"{sm['active_world_after']} | {sm['rebuilt_optimizer']} |"
        )
    rows.append("")
    rows.append("### Per-stage breakdown (ms, median)")
    rows.append("")
    header = "| strategy |"
    for _, label in STAGE_KEYS:
        header += f" {label} |"
    rows.append(header)
    rows.append("| --- |" + " ---: |" * len(STAGE_KEYS))
    for s, info in res.items():
        sm = info["summary"]
        if not sm or sm.get("survivors", 0) == 0:
            continue
        line = f"| `{s}` |"
        for key, _ in STAGE_KEYS:
            line += f" {sm.get(key, 0.0):.2f} |"
        rows.append(line)
    Path(out_path).write_text("\n".join(rows) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="*", help="recovery_bench_*.json files")
    parser.add_argument("--latest", action="store_true",
                        help="use the most recent runs/recovery_bench_*.json")
    parser.add_argument("--out-dir", default="runs/plots")
    args = parser.parse_args()

    inputs = _resolve_inputs(args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for inp in inputs:
        blob = _load(inp)
        stem = Path(inp).stem
        plot_recovery_latency(blob, str(out_dir / f"{stem}_recovery_latency.png"))
        plot_latency_breakdown(blob, str(out_dir / f"{stem}_latency_breakdown.png"))
        plot_loss_curves(blob, str(out_dir / f"{stem}_loss_curves.png"))
        write_markdown_table(blob, str(out_dir / f"{stem}_table.md"))
        print(f"plots and table for {os.path.basename(inp)} -> {out_dir}/")


if __name__ == "__main__":
    main()
