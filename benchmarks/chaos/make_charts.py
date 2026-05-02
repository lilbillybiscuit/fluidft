"""Render charts for the chaos training run."""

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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    return p.parse_args()


def step_committed_events(run_dir: Path, world: int) -> list[tuple[float, int, int, float]]:
    """Returns (ts, rank, step, loss) for every step_committed event."""
    out = []
    for r in range(world):
        for e in _read_jsonl(run_dir / f"rank_{r}.jsonl"):
            if e.get("event") == "step_committed" and "loss" in e:
                out.append((float(e["ts"]), r, int(e["step"]), float(e["loss"])))
    return sorted(out)


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    summary = json.loads((run_dir / "chaos_summary.json").read_text())
    chaos = _read_jsonl(run_dir / "chaos.jsonl")

    # The driver writes two sigkill records per kill: the bare event from
    # `kill_rank` and an augmented record with `step_at_kill`, `kill_index`,
    # and `wall_s`. We want the augmented one. (The dict-merge unpacks the
    # bare record after the "event" key, so the field name stays
    # `sigkill_sent` rather than `chaos_kill_summary`.)
    kills = [e for e in chaos
             if e.get("event") == "sigkill_sent" and "kill_index" in e]
    cohorts = [e for e in chaos if e.get("event") == "cohort_ready"]

    world = summary["world"]
    bench_start = chaos[0]["ts"] if chaos else 0
    events = step_committed_events(run_dir, world)
    if events:
        first_ts = events[0][0]
    else:
        first_ts = bench_start

    # Build a time-series of "max committed step" on rank 0 vs wall clock.
    rank0 = [(ts - first_ts, step, loss) for (ts, r, step, loss) in events if r == 0]

    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 2], hspace=0.30)
    ax_step = fig.add_subplot(gs[0])
    ax_loss = fig.add_subplot(gs[1], sharex=ax_step)

    # ---- Top panel: training-step progress vs wall ---------------------
    if rank0:
        xs, steps, _ = zip(*rank0)
        ax_step.plot(xs, steps, marker="o", color="#1f77b4", linewidth=2,
                     markersize=4, label="rank 0 committed step")
    # Annotate kill events.
    for k in kills:
        wall = k["wall_s"]
        ax_step.axvline(wall, color="#d62728", linestyle="--", alpha=0.6,
                        linewidth=1.2)
        ax_step.scatter([wall], [k.get("step_at_kill", 0)], marker="x",
                        s=130, color="#d62728", zorder=5, linewidths=2.5)
        ax_step.annotate(f"#{k['kill_index']}\nrank {k['victim']}",
                         xy=(wall, k.get("step_at_kill", 0)),
                         xytext=(wall + 5, k.get("step_at_kill", 0) + 1.5),
                         fontsize=7.5, color="#d62728")
    # Annotate cohort restarts.
    for c in cohorts:
        ax_step.axvline(c["wall_s"], color="#2ca02c", linestyle=":", alpha=0.45,
                        linewidth=1.0)

    # Build x-axis ideal-progress baseline: if no kills, how many steps would
    # we have committed in 600s? Approximate from average step time pre-first-kill.
    if rank0 and kills:
        first_kill_wall = kills[0]["wall_s"]
        pre_kill = [(t, s) for t, s, _ in rank0 if t < first_kill_wall]
        if len(pre_kill) >= 2:
            steps_per_s = (pre_kill[-1][1] - pre_kill[0][1]) / (pre_kill[-1][0] - pre_kill[0][0])
            ideal_x = np.linspace(0, summary["wall_s"], 50)
            ideal_y = steps_per_s * ideal_x
            ax_step.plot(ideal_x, ideal_y, color="#888", linestyle="-",
                         linewidth=1.5, alpha=0.6,
                         label=f"ideal no-fault projection ({steps_per_s:.2f} steps/s)")

    ax_step.set_ylabel("Step committed (rank 0)")
    ax_step.set_title(
        f"Chaos training — {summary['model']}, DP={world}, GSM8K\n"
        f"Period: kill every 30 s, rejoin window 30 s. "
        f"{summary['kill_count']} kills handled across {summary['cohort_count']} cohorts in {summary['wall_s']:.0f} s; "
        f"{summary['final_step_committed']} steps committed.")
    ax_step.grid(True, alpha=0.3)
    # Custom legend with kill marker.
    handles = [
        plt.Line2D([0], [0], color="#1f77b4", marker="o", linewidth=2,
                    markersize=5, label="rank 0 committed step"),
        plt.Line2D([0], [0], color="#888", linewidth=1.5, alpha=0.6,
                    label="ideal no-fault projection"),
        plt.Line2D([0], [0], color="#d62728", linestyle="--", marker="x",
                    markersize=8, linewidth=1.2, label="SIGKILL"),
        plt.Line2D([0], [0], color="#2ca02c", linestyle=":", linewidth=1.2,
                    label="cohort ready"),
    ]
    ax_step.legend(handles=handles, loc="upper left", fontsize=9)

    # ---- Bottom panel: loss on rank 0 vs wall --------------------------
    if rank0:
        xs, _, losses = zip(*rank0)
        ax_loss.plot(xs, losses, marker="o", color="#1f77b4", linewidth=1.5,
                     markersize=3.5)
        # Highlight every restart-resume gap with a red span.
        # The post-restart point is wherever there's a >5 s gap between
        # committed steps (training restarted from ckpt, so the next step's
        # wall_s catches up after restart).
        for i in range(1, len(xs)):
            if xs[i] - xs[i - 1] > 5:
                ax_loss.axvspan(xs[i - 1], xs[i], color="red", alpha=0.10)
    ax_loss.set_ylim(0, max((l for _, _, l in rank0), default=4) * 1.15)
    ax_loss.set_xlabel("Wall-clock seconds since first committed step")
    ax_loss.set_ylabel("Loss (rank 0)")
    ax_loss.set_title("Loss trajectory under chaos. Red bands = recovery windows "
                       "where the cohort was restarting from ckpt.pt")
    ax_loss.grid(True, alpha=0.3)

    out_dir = run_dir / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_dir / "01_chaos_progress.png", dpi=140)
    plt.close(fig)

    # ---- Second figure: kill-victim distribution + per-cycle stats ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    victim_counts: dict[int, int] = {}
    for k in kills:
        victim_counts[k["victim"]] = victim_counts.get(k["victim"], 0) + 1
    ranks = list(range(world))
    counts = [victim_counts.get(r, 0) for r in ranks]
    bars = ax.bar(ranks, counts, color=["#888" if r == 0 else "#1f77b4" for r in ranks],
                   edgecolor="black", linewidth=0.6)
    for bar, c in zip(bars, counts):
        if c > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, c + 0.05, str(c),
                    ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(ranks, [f"r{r}" for r in ranks])
    ax.set_xlabel("Rank")
    ax.set_ylabel(f"Kill count (out of {summary['kill_count']})")
    ax.set_title(f"Chaos victim distribution\n(rank 0 excluded by policy: it owns the ckpt writer)")
    ax.set_ylim(0, max(counts) + 1.5 if counts else 5)
    ax.grid(True, axis="y", alpha=0.3)

    # Right panel: per-cohort progress (gross steps run vs net steps that
    # advanced the global step counter). The difference is the rollback
    # the cohort had to redo from ckpt.pt.
    ax = axes[1]
    ckpt_every = 4
    gross: list[int] = []
    net: list[int] = []
    labels: list[str] = []
    # `step_at_kill` is the COUNT of committed steps at kill time
    # (max_step + 1 from cohort_progress).
    prev_kill_count = 0
    for i, k in enumerate(kills):
        kill_count = k.get("step_at_kill", 0)
        if i == 0:
            gross_steps = kill_count
            net_steps = gross_steps
            resume_count = 0
        else:
            resume_count = ((prev_kill_count - 1) // ckpt_every) * ckpt_every
            gross_steps = kill_count - resume_count
            net_steps = max(0, kill_count - prev_kill_count)
        gross.append(gross_steps)
        net.append(net_steps)
        labels.append(f"C{i+1}")
        prev_kill_count = kill_count
    # The final cohort never gets killed (we hit wall budget first), so its
    # gross == net up to whatever it committed. The chaos summary records
    # final_step_committed which already accounts for it.
    final_count = summary["final_step_committed"]
    if final_count > prev_kill_count:
        resume_count = ((prev_kill_count - 1) // ckpt_every) * ckpt_every
        gross.append(final_count - resume_count)
        net.append(final_count - prev_kill_count)
        labels.append(f"C{len(kills)+1}")

    x = np.arange(len(labels))
    w = 0.4
    b_gross = ax.bar(x - w/2, gross, w, color="#9bcae1",
                      edgecolor="black", linewidth=0.5,
                      label="gross steps run by cohort")
    b_net   = ax.bar(x + w/2, net, w, color="#2ca02c",
                      edgecolor="black", linewidth=0.5,
                      label="net useful step advance")
    for bar, v in zip(b_gross, gross):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.1, str(v),
                ha="center", fontsize=8.5)
    for bar, v in zip(b_net, net):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.1, str(v),
                ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x, labels)
    ax.set_xlabel("Cohort")
    ax.set_ylabel("Steps")
    ax.set_title(f"Per-cohort step accounting\n"
                 f"Net advance sums to {sum(net)} (matches summary's {summary['final_step_committed']} committed)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "02_chaos_distribution.png", dpi=140)
    plt.close(fig)

    print(f"wrote charts to {out_dir}")
    for p in sorted(out_dir.glob("*.png")):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
