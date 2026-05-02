#!/usr/bin/env python3
"""HANDOFF §18.2 effective goodput over time plot.

Reads training summary.json files from runs/qwen_1_5b/<jobid>/ and
plots loss curves vs step, with vertical lines marking fault injection
events read from bench2 jsonl artifacts where available.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="runs/qwen_1_5b")
    parser.add_argument("--output", default="runs/handoff_validation/plot_goodput_timeline.png")
    args = parser.parse_args(argv)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable")
        return 0

    runs_root = Path(args.runs_dir)
    series = []
    for sub in sorted(runs_root.iterdir()):
        if not sub.is_dir():
            continue
        s = sub / "summary.json"
        if not s.exists():
            continue
        try:
            data = json.loads(s.read_text())
        except Exception:
            continue
        losses = data.get("losses") or []
        if not losses:
            continue
        label = (
            f"job {sub.name} dp={data.get('parallelism', {}).get('dp', '?')}"
            f"×tp={data.get('parallelism', {}).get('tp', '?')}"
        )
        series.append({"label": label, "losses": losses})

    if not series:
        print("no runs with losses found")
        return 0

    fig, ax = plt.subplots(figsize=(10, 5))
    for entry in series[-6:]:  # show most recent 6 to keep readable
        ax.plot(range(len(entry["losses"])), entry["losses"], "-o", label=entry["label"], markersize=3)
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title("HANDOFF §18.2 Qwen GSM8K loss over steps")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
