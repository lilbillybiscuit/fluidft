"""Compare two chaos runs: with rejoin sleep vs without."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def step_events(run_dir: Path, world: int) -> list[tuple[float, int]]:
    """Return (ts_relative_to_first_step, step) sorted by ts, only rank 0."""
    pts = []
    for e in _read_jsonl(run_dir / "rank_0.jsonl"):
        if e.get("event") == "step_committed":
            pts.append((float(e["ts"]), int(e["step"])))
    pts.sort()
    if not pts:
        return []
    base = pts[0][0]
    return [(t - base, s) for t, s in pts]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--with-rejoin", required=True,
                   help="Run dir for the original (rejoin=30s) chaos")
    p.add_argument("--without-rejoin", required=True,
                   help="Run dir for the fast (rejoin=0) chaos")
    p.add_argument("--out-dir", required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = [
        ("with_rejoin", Path(args.with_rejoin), "30s rejoin idle (original)", "#888"),
        ("without_rejoin", Path(args.without_rejoin), "no rejoin (fast)", "#1f77b4"),
    ]

    # ---- Figure 1: cumulative steps vs wall time -----------------------
    fig, ax = plt.subplots(figsize=(13, 6))
    for tag, d, label, color in runs:
        sm = json.loads((d / "chaos_summary.json").read_text())
        events = step_events(d, sm["world"])
        if not events:
            continue
        xs = [e[0] for e in events]
        ys = [e[1] + 1 for e in events]
        ax.plot(xs, ys, color=color, marker="o", markersize=2.5,
                linewidth=1.8, label=f"{label}: {sm['final_step_committed']} steps")
        # Annotate kill events.
        chaos_events = _read_jsonl(d / "chaos.jsonl")
        kills = [e for e in chaos_events if e.get("event") == "sigkill_sent" and "kill_index" in e]
        first_step_ts = events[0][0]  # already 0
        chaos_base = chaos_events[0]["ts"] if chaos_events else 0
        for k in kills:
            wall = k["ts"] - chaos_base
            # rebase to first step ts
            rank0_events = _read_jsonl(d / "rank_0.jsonl")
            step_evs = [e for e in rank0_events if e.get("event") == "step_committed"]
            if not step_evs:
                continue
            base = step_evs[0]["ts"]
            wall_rebased = k["ts"] - base
            ax.scatter([wall_rebased], [k.get("step_at_kill", 0)],
                       marker="x", color="#d62728", s=60, zorder=5,
                       linewidths=1.8, alpha=0.9)
    ax.set_xlabel("Wall-clock seconds since first committed step")
    ax.set_ylabel("Cumulative steps committed (rank 0)")
    ax.set_title("Chaos throughput: with vs without rejoin idle\n"
                 "Both runs use period=60s training between kills, same Qwen 1.5B + GSM8K, ckpt-restart recovery")
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "01_throughput_comparison.png", dpi=140)
    plt.close(fig)

    # ---- Figure 2: per-kill recovery latency distribution -------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: per-kill recovery latency for the fast run.
    ax = axes[0]
    fast = Path(args.without_rejoin)
    chaos = _read_jsonl(fast / "chaos.jsonl")
    lats = [e["latency_s"] for e in chaos
            if e.get("event") == "recovery_latency_observed"]
    if lats:
        kill_idx = list(range(1, len(lats) + 1))
        bars = ax.bar(kill_idx, lats, color="#1f77b4", edgecolor="black",
                       linewidth=0.6)
        for bar, v in zip(bars, lats):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.2, f"{v:.2f}s",
                    ha="center", fontsize=9)
        mean = sum(lats) / len(lats)
        ax.axhline(mean, color="#d62728", linestyle="--", alpha=0.7,
                   label=f"mean = {mean:.2f}s")
        ax.set_ylim(0, max(lats) * 1.18)
    ax.set_xlabel("Kill index")
    ax.set_ylabel("Recovery latency (s)")
    ax.set_title("Per-kill recovery latency (fast chaos run)\n"
                 "kill_ts → first post-recovery step on rank 0")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    # Right: stacked bar — utilization breakdown for both runs.
    ax = axes[1]
    cats = []
    for tag, d, label, color in runs:
        sm = json.loads((d / "chaos_summary.json").read_text())
        chaos_evs = _read_jsonl(d / "chaos.jsonl")
        kills = [e for e in chaos_evs if e.get("event") == "sigkill_sent"
                 and "kill_index" in e]
        cohort_ready = [e for e in chaos_evs if e.get("event") == "cohort_ready"]
        # rough breakdown (seconds):
        wall = sm["wall_s"]
        kill_count = sm["kill_count"]
        # boot time per cohort: kill_ts -> cohort_ready - rejoin_pause
        # use mean recovery latency where available
        latencies = [e["latency_s"] for e in chaos_evs
                     if e.get("event") == "recovery_latency_observed"]
        mean_lat = sum(latencies) / len(latencies) if latencies else 0
        # rejoin time: 30s if "with_rejoin" else 0s
        rejoin_per = 30.0 if tag == "with_rejoin" else 0.0
        rejoin_total = rejoin_per * kill_count
        recovery_total = mean_lat * kill_count if latencies else (kill_count * 30.0)
        # initial boot for cohort 1 (estimated from rank 0 model_ready)
        r0 = _read_jsonl(d / "rank_0.jsonl")
        boot_evs = [e for e in r0 if e.get("event") == "boot"]
        ready_evs = [e for e in r0 if e.get("event") == "model_ready"]
        initial_boot = (ready_evs[0]["ts"] - boot_evs[0]["ts"]) if (ready_evs and boot_evs) else 10.0
        # Useful training = wall - rejoin_total - recovery_total - initial_boot
        useful = max(0, wall - rejoin_total - recovery_total - initial_boot)

        cats.append({
            "label": label, "color": color, "wall": wall,
            "useful": useful, "recovery": recovery_total,
            "rejoin": rejoin_total, "boot": initial_boot,
            "steps": sm["final_step_committed"],
        })

    x = np.arange(len(cats))
    w = 0.55
    bottoms = np.zeros(len(cats))
    parts = [
        ("useful training",     "useful",    "#2ca02c"),
        ("recovery (model load + DDP init)", "recovery", "#ff7f0e"),
        ("rejoin idle",          "rejoin",   "#888"),
        ("initial cohort boot", "boot",      "#cccccc"),
    ]
    for label, key, color in parts:
        vals = np.array([c[key] for c in cats])
        ax.bar(x, vals, w, bottom=bottoms, color=color, edgecolor="black",
               linewidth=0.5, label=label)
        for xi, (v, b) in enumerate(zip(vals, bottoms)):
            if v > 8:
                ax.text(xi, b + v/2, f"{v:.0f}s", ha="center", va="center",
                        fontsize=9, color="white", fontweight="bold")
        bottoms += vals
    for xi, c in enumerate(cats):
        ax.text(xi, c["wall"] + 8, f"{c['steps']} steps\n@ {c['steps']/c['wall']:.3f} steps/s",
                ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(x, [c["label"] for c in cats], fontsize=9)
    ax.set_ylabel("Wall-clock seconds")
    ax.set_title("Wall-time utilization breakdown")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_ylim(0, max(c["wall"] for c in cats) * 1.20)
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "02_recovery_and_utilization.png", dpi=140)
    plt.close(fig)

    print(f"wrote charts to {out_dir}")
    for p in sorted(out_dir.glob("*.png")):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
