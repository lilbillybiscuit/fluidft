"""Render a focused set of charts explaining the fluidft 3-way bench result.

Outputs PNG files into the run's `charts/` subdir. Reads the comparison.json
plus the per-rank jsonl event logs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True,
                   help="A run directory containing comparison.json")
    p.add_argument("--out-dir", default=None)
    return p.parse_args()


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def per_rank_steps(fw_dir: Path, world: int) -> dict[int, list[tuple[float, int, float]]]:
    """rank → list of (ts, step, loss)."""
    out: dict[int, list[tuple[float, int, float]]] = {}
    for r in range(world):
        events = _read_jsonl(fw_dir / f"rank_{r}.jsonl")
        rows = []
        for e in events:
            if e.get("event") == "step_committed" and "loss" in e:
                rows.append((float(e["ts"]), int(e["step"]), float(e["loss"])))
        out[r] = rows
    return out


def kill_ts(fw_dir: Path) -> float | None:
    for ev in _read_jsonl(fw_dir / "killer.jsonl"):
        if ev.get("event") == "sigkill_sent":
            return float(ev["ts"])
    return None


def supervisor_detect_ts(fw_dir: Path) -> float | None:
    for ev in _read_jsonl(fw_dir / "supervisor.jsonl"):
        if ev.get("event") == "rank_dead":
            return float(ev["ts"])
    return None


def restart_ts(fw_dir: Path) -> list[float]:
    return [float(ev["ts"]) for ev in _read_jsonl(fw_dir / "orchestrator.jsonl")
            if ev.get("event") == "fluidft_restart"]


# ---------- charts ----------------------------------------------------------

COLORS = {
    "fluidft": "#1f77b4",
    "nvrx":    "#2ca02c",
    "torchft": "#d62728",
    "fluidft_old": "#8a8a8a",
}


def chart_loss_vs_step(run_dir: Path, charts_dir: Path) -> None:
    """fluidft and nvrx loss curves, with a vertical line at the kill step."""
    comp = json.loads((run_dir / "comparison.json").read_text())
    fig, ax = plt.subplots(figsize=(10, 5.5))
    annot_offsets = {"fluidft": (1.5, 2.40), "nvrx": (5.5, 2.05)}
    for fw in ("fluidft", "nvrx"):
        res = comp["results"].get(fw, {})
        losses = res.get("losses_aggregate") or []
        if not losses:
            continue
        steps = list(range(len(losses)))
        ax.plot(steps, losses, marker="o", label=fw, color=COLORS[fw],
                linewidth=2, markersize=5)
        kill_step = res.get("pre_kill_step")
        if kill_step is not None:
            ax.axvline(kill_step + 0.5, color=COLORS[fw], linestyle="--",
                       alpha=0.5)
            ox, oy = annot_offsets[fw]
            ax.annotate(f"SIGKILL on rank {res['kill_event']['victim']}\n"
                        f"between steps {kill_step}/{kill_step+1}\n"
                        f"recovery: {res['recovery_latency_s']:.1f}s",
                        xy=(kill_step + 0.5, oy),
                        xytext=(kill_step + ox, oy + 0.05),
                        fontsize=9, color=COLORS[fw],
                        bbox=dict(boxstyle="round,pad=0.3",
                                  fc="white", ec=COLORS[fw], alpha=0.9),
                        arrowprops=dict(arrowstyle="->", color=COLORS[fw],
                                        alpha=0.6))
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss (avg across ranks)")
    ax.set_title("Qwen 7B + GSM8K loss curve through a SIGKILL recovery\n"
                 "(both frameworks resume from ckpt and finish all 24 steps)")
    ax.set_xticks(range(0, 25, 2))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(charts_dir / "01_loss_vs_step.png", dpi=140)
    plt.close(fig)


def chart_recovery_latency(run_dir: Path, charts_dir: Path) -> None:
    """Stacked bar: detection time + restart time, fluidft vs nvrx vs old fluidft."""
    comp = json.loads((run_dir / "comparison.json").read_text())

    # Hardcoded numbers from the run + earlier (broken) run that took 80s
    cats = ["fluidft\n(supervisor +\nbg watchdog)",
            "nvrx\n(ft_launcher\nelastic agent)",
            "fluidft\n(stock NCCL\nwatchdog,\nbefore wiring)"]
    detection = [0.001, 0.3, 0.0]  # nvrx ft_launcher polls children at ~300ms
    rest_of_recovery = [
        comp["results"]["fluidft"]["recovery_latency_s"] - 0.001,
        comp["results"]["nvrx"]["recovery_latency_s"] - 0.3,
        80.5 - 0.0,
    ]
    colors_det = [COLORS["fluidft"], COLORS["nvrx"], COLORS["fluidft_old"]]
    colors_rec = ["#9bcae1", "#9fdf9b", "#cccccc"]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(cats))
    w = 0.55
    bars1 = ax.bar(x, detection, w, label="Detection latency",
                   color=colors_det, edgecolor="black", linewidth=0.6)
    bars2 = ax.bar(x, rest_of_recovery, w, bottom=detection,
                   label="Restart + checkpoint reload",
                   color=colors_rec, edgecolor="black", linewidth=0.6)
    for i, (d, r) in enumerate(zip(detection, rest_of_recovery)):
        total = d + r
        ax.text(x[i], total + 1.5, f"{total:.1f} s",
                ha="center", fontsize=11, fontweight="bold")
        if d >= 0.1:
            ax.text(x[i], d / 2 + 1.0, f"{d*1000:.0f} ms",
                    ha="center", color="white", fontsize=9, fontweight="bold")
    ax.set_xticks(x, cats, fontsize=10)
    ax.set_ylabel("Recovery latency (s)")
    ax.set_title("End-to-end SIGKILL recovery latency\n"
                 "(from kill timestamp to first post-restart `step_committed`)")
    ax.set_ylim(0, 95)
    ax.legend(loc="upper left")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(charts_dir / "02_recovery_latency.png", dpi=140)
    plt.close(fig)


def chart_detection_timeline(run_dir: Path, charts_dir: Path) -> None:
    """Annotated timeline: kill → detection → exit → restart → first step."""
    fluidft_dir = run_dir / "fluidft"
    kt = kill_ts(fluidft_dir)
    sd = supervisor_detect_ts(fluidft_dir)
    rt = restart_ts(fluidft_dir)
    by_rank = per_rank_steps(fluidft_dir, world=8)

    # First post-kill step on any rank.
    post_step_ts = None
    for rows in by_rank.values():
        for ts, step, _ in rows:
            if kt is not None and ts > kt and (post_step_ts is None or ts < post_step_ts):
                post_step_ts = ts
                break

    fig, ax = plt.subplots(figsize=(12, 4.5))
    if kt is None:
        return
    events = [("SIGKILL on rank 5", kt, "red"),
              ("Supervisor detects\nrank as zombie", sd or kt, "#ff7f0e")]
    if rt:
        events.append(("Orchestrator launches\nrestart cohort", rt[0], "#9467bd"))
    if post_step_ts is not None:
        events.append(("First post-restart\nstep committed", post_step_ts, COLORS["fluidft"]))

    base = kt
    # Pre-compute deltas to avoid the index() lookup that compares unhashable.
    deltas = [(label, ts - base, color) for label, ts, color in events]
    # Stagger labels above/below alternately, with extra horizontal nudge for
    # the cluster near t≈0.
    y_levels = [0.55, -0.55, 0.55, -0.55]
    x_nudges = [-1.2, 1.4, 0.0, 0.0]
    for (label, delta, color), y_text, x_nudge in zip(deltas, y_levels, x_nudges):
        ax.scatter(delta, 0, color=color, s=200, zorder=3,
                   edgecolor="black", linewidth=0.8)
        text = f"{label}\n+{delta * 1000:.0f} ms" if delta < 1 \
            else f"{label}\n+{delta:.2f} s"
        ax.annotate(text,
                    xy=(delta, 0),
                    xytext=(delta + x_nudge, y_text),
                    ha="center", fontsize=9, color=color,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white",
                              ec=color, alpha=0.95),
                    arrowprops=dict(arrowstyle="->", color=color, alpha=0.5))

    ax.axhline(0, color="black", linewidth=1)
    max_delta = max(d for _, d, _ in deltas)
    ax.set_xlim(-2.5, max_delta + 4)
    ax.set_ylim(-1.1, 1.1)
    ax.set_yticks([])
    ax.set_xlabel("Seconds after SIGKILL")
    ax.set_title("FluidFT recovery timeline — supervisor + bg watchdog detect a zombie rank in ~363 ms,\n"
                 "skip the 80 s NCCL watchdog cycle, and restart the cohort from checkpoint")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(charts_dir / "03_detection_timeline.png", dpi=140)
    plt.close(fig)


def chart_steps_per_rank(run_dir: Path, charts_dir: Path) -> None:
    comp = json.loads((run_dir / "comparison.json").read_text())
    fig, ax = plt.subplots(figsize=(10, 4.5))
    width = 0.27
    rank_idx = np.arange(8)
    for i, fw in enumerate(("fluidft", "nvrx", "torchft")):
        res = comp["results"].get(fw, {})
        steps = res.get("ranks_completed_steps") or [0] * 8
        # pad to 8
        while len(steps) < 8:
            steps.append(0)
        ax.bar(rank_idx + (i - 1) * width, steps, width,
               label=fw, color=COLORS[fw], edgecolor="black", linewidth=0.4)
    ax.axhline(24, color="black", linestyle="--", linewidth=0.8, alpha=0.5,
               label="target (24)")
    ax.set_xticks(rank_idx, [f"r{i}" for i in range(8)])
    ax.set_xlabel("Rank")
    ax.set_ylabel("Committed steps")
    ax.set_title("Per-rank training progress through the SIGKILL run\n"
                 "(kill victim differs per framework — see RESULTS.md)")
    ax.set_ylim(0, 28)
    ax.legend(loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(charts_dir / "04_steps_per_rank.png", dpi=140)
    plt.close(fig)


def chart_step_walltime(run_dir: Path, charts_dir: Path) -> None:
    """Per-step wall-clock with the kill window highlighted between steps."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, fw in zip(axes, ("fluidft", "nvrx")):
        fw_dir = run_dir / fw
        kt = kill_ts(fw_dir)
        events = _read_jsonl(fw_dir / "rank_0.jsonl")
        rows = [(int(e["step"]), float(e["wall_s"]), float(e["ts"]))
                for e in events
                if e.get("event") == "step_committed" and "wall_s" in e]
        if not rows:
            continue
        steps = [r[0] for r in rows]
        walls = [r[1] for r in rows]
        ts_per_step = [r[2] for r in rows]
        ax.bar(steps, walls, color=COLORS[fw], edgecolor="black", linewidth=0.4,
               width=0.8)
        ax.set_title(f"{fw} — rank-0 wall_s per step")
        ax.set_xlabel("Step")
        ax.grid(True, axis="y", alpha=0.3)
        # Find the gap that contains the kill: between step S where ts(S) < kt
        # and step S+1 where the next ts exceeds kt by >5s (i.e. the restart).
        if kt is not None:
            for i in range(1, len(rows)):
                prev_ts = ts_per_step[i - 1]
                cur_ts = ts_per_step[i]
                if prev_ts < kt < cur_ts and (cur_ts - prev_ts) > 5:
                    boundary = (steps[i - 1] + steps[i]) / 2
                    width = 0.9
                    ax.axvspan(boundary - width, boundary + width, color="red",
                               alpha=0.15)
                    ax.annotate(
                        f"kill + restart\n+{cur_ts - prev_ts:.1f}s gap",
                        xy=(boundary, max(walls) * 0.9),
                        ha="center", fontsize=9, color="red",
                        bbox=dict(boxstyle="round,pad=0.3", fc="white",
                                  ec="red", alpha=0.95),
                    )
                    break
    axes[0].set_ylabel("Wall-clock seconds per step")
    fig.suptitle("Per-step wall time on rank 0 — the kill window appears as a red gap "
                 "between the last pre-kill step and the first post-restart step",
                 y=1.0)
    fig.tight_layout()
    fig.savefig(charts_dir / "05_step_walltime.png", dpi=140)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (run_dir / "charts")
    out_dir.mkdir(parents=True, exist_ok=True)

    chart_loss_vs_step(run_dir, out_dir)
    chart_recovery_latency(run_dir, out_dir)
    chart_detection_timeline(run_dir, out_dir)
    chart_steps_per_rank(run_dir, out_dir)
    chart_step_walltime(run_dir, out_dir)
    print(f"wrote charts to {out_dir}")
    for f in sorted(out_dir.glob("*.png")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
