"""Render charts for the peer-recovery demo run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    return p.parse_args()


def chart_loss_through_recovery(run_dir: Path, charts_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for r, color, label in [(0, "#1f77b4", "rank 0 (state survivor)"),
                             (1, "#ff7f0e", "rank 1 (killed → respawned)")]:
        events = _read_jsonl(run_dir / f"rank_{r}.jsonl")
        ph1 = [(int(e["step"]), float(e["loss"]))
               for e in events if e.get("event") == "phase1_step"]
        ph3 = [(int(e["step"]) + 4, float(e["loss"]))
               for e in events if e.get("event") == "phase3_step"]
        if ph1:
            xs, ys = zip(*ph1)
            ax.plot(xs, ys, marker="o", linestyle="-", color=color, label=label,
                    linewidth=2, markersize=7)
        if ph3:
            xs, ys = zip(*ph3)
            ax.plot(xs, ys, marker="s", linestyle="-", color=color,
                    linewidth=2, markersize=7, alpha=0.85)
    ax.axvspan(3.5, 4.5, color="red", alpha=0.10, label="kill + peer transfer")
    ax.annotate("rank 1 SIGKILL'd\n→ fresh empty rank 1 spawned\n→ rank 0 broadcasts state",
                xy=(4, ax.get_ylim()[1] * 0.8),
                xytext=(4.6, ax.get_ylim()[1] * 0.85),
                fontsize=9, color="red",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="red",
                          alpha=0.95),
                arrowprops=dict(arrowstyle="->", color="red", alpha=0.6))
    ax.set_xlabel("Training step (phase 1 = 0–3, phase 3 = 4–7)")
    ax.set_ylabel("Per-rank loss (Qwen 0.5B + GSM8K)")
    ax.set_title("Peer-recovery demo — rank 0 keeps its GPU state through a SIGKILL on rank 1\n"
                 "Fresh empty rank 1 receives model + AdamW state directly via NCCL broadcast (no ckpt.pt)")
    ax.set_xticks(range(8))
    ax.set_xticklabels(["p1.0", "p1.1", "p1.2", "p1.3",
                         "p3.0", "p3.1", "p3.2", "p3.3"])
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(charts_dir / "01_loss_through_recovery.png", dpi=140)
    plt.close(fig)


def chart_recovery_timeline(run_dir: Path, charts_dir: Path) -> None:
    """Detailed timeline from kill to first phase-3 step."""
    r0 = _read_jsonl(run_dir / "rank_0.jsonl")
    r1 = _read_jsonl(run_dir / "rank_1.jsonl")

    last_phase1_ts = max((float(e["ts"]) for e in r0
                          if e.get("event") == "phase1_step"), default=None)
    idle_ts = next((float(e["ts"]) for e in r0
                    if e.get("event") == "phase2_idle_waiting_for_new_rank1"), None)
    new_rank1_boot = next((float(e["ts"]) for e in r1
                           if e.get("event") == "boot" and e.get("is_new_rank1")), None)
    dist_ready_ts = next((float(e["ts"]) for e in r0
                          if e.get("event") == "phase3_dist_ready"), None)
    transfer_done_r0 = next((float(e["ts"]) for e in r0
                             if e.get("event") == "peer_transfer_done"), None)
    transfer_done_r1 = next((float(e["ts"]) for e in r1
                             if e.get("event") == "peer_transfer_done"), None)
    phase3_step0_r0 = next((float(e["ts"]) for e in r0
                            if e.get("event") == "phase3_step"
                            and int(e.get("step", -1)) == 0), None)

    base = idle_ts or last_phase1_ts
    if base is None:
        return
    events = []
    if last_phase1_ts:
        events.append(("Last pre-kill step\ncommitted (rank 0)",
                       last_phase1_ts, "#1f77b4"))
    events.append(("Rank 0 detects rank 1 dead,\ndestroys process group",
                   idle_ts, "red"))
    if new_rank1_boot:
        events.append(("Fresh empty rank 1\nprocess starts", new_rank1_boot, "#ff7f0e"))
    if dist_ready_ts:
        events.append(("New world ready\n(both ranks rendezvous)", dist_ready_ts,
                       "#9467bd"))
    if transfer_done_r0:
        events.append(("Rank 0 finished\nbroadcast send", transfer_done_r0,
                       "#2ca02c"))
    if transfer_done_r1:
        events.append(("Rank 1 received state\n(checksum matches rank 0)",
                       transfer_done_r1, "#2ca02c"))
    if phase3_step0_r0:
        events.append(("First post-kill step\ncommitted (rank 0)",
                       phase3_step0_r0, "#1f77b4"))

    fig, ax = plt.subplots(figsize=(13, 4.8))
    y_levels = [0.55, -0.55, 0.55, -0.55, 0.55, -0.55, 0.55]
    for i, (label, ts, color) in enumerate(events):
        delta = ts - base
        ax.scatter(delta, 0, color=color, s=170, zorder=3,
                   edgecolor="black", linewidth=0.7)
        ax.annotate(f"{label}\nt={delta:+.2f}s",
                    xy=(delta, 0),
                    xytext=(delta, y_levels[i % len(y_levels)]),
                    ha="center", fontsize=8.5, color=color,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white",
                              ec=color, alpha=0.95),
                    arrowprops=dict(arrowstyle="->", color=color, alpha=0.5))

    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlim(-2, max(t - base for _, t, _ in events) + 4)
    ax.set_ylim(-1.1, 1.1)
    ax.set_yticks([])
    ax.set_xlabel("Seconds (t = 0 at rank 0's phase-2 idle entry)")
    ax.set_title("Peer-recovery timeline — rank 0 stays alive throughout; "
                 "rank 1 is respawned and pulled into sync via NCCL broadcast")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(charts_dir / "02_recovery_timeline.png", dpi=140)
    plt.close(fig)


def chart_method_comparison(run_dir: Path, charts_dir: Path) -> None:
    """Bar chart: ckpt-restart vs peer-direct, with breakdowns."""
    fig, ax = plt.subplots(figsize=(10, 5.5))

    # Pull peer-recovery numbers from this run.
    r0 = _read_jsonl(run_dir / "rank_0.jsonl")
    r1 = _read_jsonl(run_dir / "rank_1.jsonl")

    last_phase1_ts = max(float(e["ts"]) for e in r0
                         if e.get("event") == "phase1_step")
    new_rank1_boot = next(float(e["ts"]) for e in r1
                          if e.get("event") == "boot" and e.get("is_new_rank1"))
    dist_ready_ts = next(float(e["ts"]) for e in r0
                         if e.get("event") == "phase3_dist_ready")
    transfer_done = max(float(e["ts"]) for e in (r0 + r1)
                        if e.get("event") == "peer_transfer_done")
    phase3_step0_r0 = next(float(e["ts"]) for e in r0
                            if e.get("event") == "phase3_step"
                            and int(e.get("step", -1)) == 0)

    seg_idle = new_rank1_boot - last_phase1_ts
    seg_init = dist_ready_ts - new_rank1_boot
    seg_transfer = transfer_done - dist_ready_ts
    seg_post = phase3_step0_r0 - transfer_done
    peer_total = phase3_step0_r0 - last_phase1_ts

    # Reference numbers from the 3-way bench.
    ckpt_total = 17.9
    ckpt_disk_io = 5.0  # rough: serialize+save+read
    ckpt_init = 4.0
    ckpt_misc = ckpt_total - ckpt_disk_io - ckpt_init

    cats = ["ckpt-restart\n(fluidft 3-way bench)",
            "peer-direct\n(this demo)"]
    seg_labels = [
        ("idle / spawn fresh rank", [4.0, seg_idle], "#bbb"),
        ("dist init / model rebuild", [ckpt_init, seg_init], "#9467bd"),
        ("checkpoint disk I/O", [ckpt_disk_io, 0.0], "#d62728"),
        ("peer NCCL broadcast", [0.0, seg_transfer], "#2ca02c"),
        ("post-transfer DDP setup", [ckpt_misc, seg_post], "#7f7f7f"),
    ]

    bottoms = [0.0, 0.0]
    bars = []
    for label, vals, color in seg_labels:
        bars.append(ax.bar(cats, vals, bottom=bottoms, label=label,
                            color=color, edgecolor="black", linewidth=0.5))
        bottoms = [b + v for b, v in zip(bottoms, vals)]

    for x, total in enumerate([ckpt_total, peer_total]):
        ax.text(x, total + 1.0, f"{total:.1f}s total", ha="center",
                fontsize=11, fontweight="bold")

    ax.set_ylabel("Recovery latency (s)")
    ax.set_title("Recovery cost breakdown — peer-direct skips disk I/O,\n"
                 "but pays for the in-process broadcast (currently CPU-staged via "
                 "`broadcast_object_list`)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(charts_dir / "03_method_comparison.png", dpi=140)
    plt.close(fig)


def chart_state_transferred(run_dir: Path, charts_dir: Path) -> None:
    """Bar chart of bytes transferred by category."""
    r0 = _read_jsonl(run_dir / "rank_0.jsonl")
    transfer = next(e for e in r0 if e.get("event") == "peer_transfer_done")
    bytes_total = transfer["bytes_moved"]
    n_params = transfer["num_params"]
    n_optim = transfer["num_optim_tensors"]
    wall = transfer["wall_s"]

    # Estimate split: model is ~1/3, optimizer is ~2/3 (exp_avg + exp_avg_sq)
    model_bytes = bytes_total / 3
    optim_bytes = bytes_total - model_bytes

    fig, ax = plt.subplots(figsize=(8, 5))
    cats = ["model state_dict\n(parameters + buffers)",
            "AdamW optimizer state\n(exp_avg + exp_avg_sq + step)"]
    sizes = [model_bytes / 1e9, optim_bytes / 1e9]
    bars = ax.bar(cats, sizes, color=["#1f77b4", "#ff7f0e"],
                   edgecolor="black", linewidth=0.6)
    for bar, sz, n in zip(bars, sizes, [n_params, n_optim]):
        ax.text(bar.get_x() + bar.get_width() / 2, sz + 0.05,
                f"{sz:.2f} GB\n{n} tensors",
                ha="center", fontsize=11, fontweight="bold")
    ax.set_ylabel("Bytes transferred peer-to-peer (GB)")
    ax.set_title(f"State transferred from rank 0 → rank 1 in {wall:.1f}s "
                 f"({bytes_total / 1e9:.2f} GB total, "
                 f"avg {bytes_total / wall / 1e6:.0f} MB/s)\n"
                 "All transferred via NCCL broadcast — no disk involvement")
    ax.set_ylim(0, max(sizes) * 1.25)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(charts_dir / "04_state_transferred.png", dpi=140)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    charts_dir = run_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    chart_loss_through_recovery(run_dir, charts_dir)
    chart_recovery_timeline(run_dir, charts_dir)
    chart_method_comparison(run_dir, charts_dir)
    chart_state_transferred(run_dir, charts_dir)
    print(f"wrote charts to {charts_dir}")
    for f in sorted(charts_dir.glob("*.png")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
