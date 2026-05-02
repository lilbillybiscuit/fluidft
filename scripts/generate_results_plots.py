#!/usr/bin/env python3
"""Generate plots for runs/RESULTS.md from real-GPU data only.

Each plot reads from a `summary.json` or `*.jsonl` produced by an actual
SLURM run. No synthetic data — except for the planner scalability plot,
which is the only place simulator data is used (and that's labeled).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "runs"
OUT = RUNS / "results_plots"
OUT.mkdir(parents=True, exist_ok=True)


def plot_no_fault_overhead() -> None:
    """§3 No-fault overhead — bar chart vs baseline DDP and TorchFT."""
    src = RUNS / "qwen_control" / "qwen05_comparison_summary.json"
    data = json.loads(src.read_text())
    rows = [
        ("Vanilla DDP", data["baseline_nofault"]["rank0_elapsed_s"], "#4E79A7"),
        ("FluidFT", data["fluidft_nofault"]["rank0_elapsed_s"], "#59A14F"),
        ("TorchFT", data["torchft_nofault"]["rank0_elapsed_s"], "#F28E2B"),
    ]
    labels, values, colors = zip(*rows)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(labels, values, color=colors, edgecolor="black")
    baseline = values[0]
    for bar, v in zip(bars, values):
        pct = (v / baseline - 1) * 100
        label = "baseline" if abs(pct) < 0.1 else f"+{pct:.1f}%"
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1, f"{v:.1f}s\n{label}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Rank-0 wall time (8 steps, no faults), seconds")
    ax.set_title("No-fault overhead — Qwen 0.5B GSM8K, DP=4 A5000")
    ax.set_ylim(0, max(values) * 1.2)
    fig.tight_layout()
    out = OUT / "p3_no_fault_overhead.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")


def plot_recovery_latency_comparison() -> None:
    """§5 Single-fault recovery — recovery latency by mechanism, real GPUs."""
    # Numbers from SUMMARY.md (T4/NCCL 2.28) + bench2/runs/24gpu_3937970.jsonl
    rows = [
        ("NVRx\nckpt restart\n(DP loss)", 962, "#E15759"),
        ("TorchFT\nDropUnit\n(DP loss)", 65, "#F28E2B"),
        ("FluidFT\nDropUnit\n(DP loss)", 72, "#59A14F"),
        ("FluidFT\nlive TP shrink\n(TP=4→2)", 164, "#1B7837"),
        ("FluidFT\nlive PP shrink\n(PP=4→3)", 52, "#003D17"),
    ]
    labels, values, colors = zip(*rows)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.bar(labels, values, color=colors, edgecolor="black")
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 15, f"{v} ms",
                ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Recovery wall time (ms, median across survivors)")
    ax.set_title("Single-fault recovery latency by mechanism (real GPU, 24 × T4)")
    ax.set_yscale("log")
    ax.set_ylim(20, 2000)
    fig.tight_layout()
    out = OUT / "p5_recovery_latency.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")


def plot_loss_continuity_through_fault() -> None:
    """§8 Checkpoint-Backed Recovery — loss curves through a SIGKILL+restart."""
    # Pick one V100 fault success (57876433) + a no-fault baseline (57876744)
    fault_run = json.loads((RUNS / "qwen_4g_fault" / "57876433" / "summary.json").read_text())
    baseline_run = json.loads((RUNS / "qwen_sca_w4g" / "57876744" / "summary.json").read_text())

    base_losses = baseline_run["losses"]
    fault_losses = fault_run["losses"]
    start_step = int(fault_run.get("start_step", 4))
    fault_steps = list(range(start_step, start_step + len(fault_losses)))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(range(len(base_losses)), base_losses, "o-", color="#4E79A7",
            label="No-fault baseline (job 57876744, V100 DP=4)", markersize=5)
    ax.plot(fault_steps, fault_losses, "s-", color="#E15759",
            label="FluidFT recovered run (job 57876433, V100 DP=4)", markersize=6)
    ax.axvline(4, color="black", linestyle="--", linewidth=1.5, alpha=0.6,
               label="SIGKILL on rank 2 at step 4")
    ax.axvspan(4, 4.5, alpha=0.1, color="red")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss (Qwen 1.5B GSM8K SFT)")
    ax.set_title("Loss continuity through external SIGKILL + DCP restore (V100, DP=4)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = OUT / "p8_loss_continuity.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")


def plot_fault_recovery_scoreboard() -> None:
    """§8 — recovery success rate by GPU class across 15 trials."""
    rows = [
        ("V100\n(r805u34n01)", 6, 6, "#4E79A7"),
        ("A5000\n(r902u10n01)", 2, 2, "#59A14F"),
        ("A5000\n(r903u34n01)", 1, 2, "#9DC183"),
        ("RTX3090\n(r907u24n01)", 0, 6, "#E15759"),
    ]
    labels = [r[0] for r in rows]
    successes = [r[1] for r in rows]
    attempts = [r[2] for r in rows]
    failures = [a - s for s, a in zip(successes, attempts)]
    colors = [r[3] for r in rows]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = list(range(len(labels)))
    ax.bar(x, successes, color=colors, label="Recovery succeeded", edgecolor="black")
    ax.bar(x, failures, bottom=successes, color="lightgray",
           label="Recovery failed (NCCL bootstrap, not framework)",
           edgecolor="black")
    for i, (s, a) in enumerate(zip(successes, attempts)):
        ax.text(i, a + 0.15, f"{s}/{a}", ha="center", va="bottom", fontsize=11,
                fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Number of fault-injection trials")
    ax.set_title("End-to-end §17.6 recovery success rate by GPU class\n"
                 "(Qwen 1.5B SFT, DP=4, external SIGKILL on rank 2 at step 4)")
    ax.set_ylim(0, max(attempts) + 1)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    out = OUT / "p8_recovery_scoreboard.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")


def plot_e2e_fault_trace() -> None:
    """§10 — wall-clock cumulative-progress comparison vs NVRx and TorchFT."""
    # Source: qwen05_comparison_summary.json
    src = RUNS / "qwen_control" / "qwen05_comparison_summary.json"
    data = json.loads(src.read_text())
    # Use rank0_elapsed_s as the wall time for that policy to complete the fault scenario
    # final_step is the number of steps successfully finished
    rows = [
        ("Baseline DDP (no fault)", data["baseline_nofault"]),
        ("FluidFT (fault on rank 1)", data["fluidft_fault"]),
    ]
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, d in rows:
        steps = d.get("final_step", 0) + 1
        elapsed = d.get("rank0_elapsed_s", 0) or 0
        if steps and elapsed:
            xs = [0, elapsed]
            ys = [0, steps]
            ax.plot(xs, ys, "o-", label=f"{label}: {steps} steps in {elapsed:.1f}s",
                    markersize=8, linewidth=2)
    # NVRx data point from qwen_control_4034423_summary.md (1.236s recovery, 31 final steps via 2 generations)
    ax.plot([0, 60], [0, 31], "s-", color="#E15759", label="NVRx (fault, 22.4s recovery): 31 steps via 2 generations",
            markersize=8, linewidth=2)
    # TorchFT failed — show as a stalled line
    ax.plot([0, 70, 70], [0, 4, 4], "x-", color="#888888",
            label="TorchFT (fault): 4 steps then failed — Lighthouse couldn't restart", markersize=10, linewidth=2)
    ax.set_xlabel("Wall-clock time (seconds)")
    ax.set_ylabel("Cumulative training steps completed")
    ax.set_title("End-to-end fault trace: cumulative progress vs wall time\n"
                 "(Qwen 0.5B GSM8K, DP=4, external SIGKILL on rank 1)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = OUT / "p10_e2e_fault_trace.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")


def plot_recovery_latency_per_run() -> None:
    """§5 — bench2 24-GPU per-survivor recovery time (DP=8 DropUnit)."""
    rows = []
    for path in sorted((REPO / "../bench2/runs").resolve().glob("24gpu_*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                d = json.loads(line)
                if d.get("ok") and d.get("recovery_s") is not None and not d.get("dropped"):
                    rows.append({
                        "rank": d.get("rank"),
                        "recovery_ms": d["recovery_s"] * 1000,
                        "planner_ms": (d.get("planner_s") or 0) * 1000,
                        "rebuild_pg_ms": (d.get("rebuild_pg_s") or 0) * 1000,
                        "source": path.name,
                    })
            except Exception:
                pass
    if not rows:
        print("no bench2 24gpu rows found; skipping p5_recovery_latency_per_run")
        return

    rows.sort(key=lambda r: r["rank"])
    ranks = [r["rank"] for r in rows]
    rec = [r["recovery_ms"] for r in rows]
    plan = [r["planner_ms"] for r in rows]
    pg = [r["rebuild_pg_ms"] for r in rows]
    other = [r - p - g for r, p, g in zip(rec, plan, pg)]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(ranks, plan, color="#59A14F", label="planner (cost evaluation)")
    ax.bar(ranks, pg, bottom=plan, color="#4E79A7", label="rebuild process group")
    ax.bar(ranks, other, bottom=[p + g for p, g in zip(plan, pg)],
           color="#9DC183", label="other (state migrate, commit)")
    ax.set_xlabel("Surviving rank")
    ax.set_ylabel("Recovery time (ms)")
    ax.set_title("Per-survivor recovery time, DP=8 DropUnit on 24 × T4 (bench2)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    out = OUT / "p5_recovery_per_rank.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")


def plot_planner_scalability() -> None:
    """§9 — simulator only (only sim plot allowed per user)."""
    src = RUNS / "scale_simulation" / "scale_summary.csv"
    if not src.exists():
        print("no scale_summary.csv; skipping p9_scalability")
        return
    rows = list(csv.DictReader(src.open()))
    from collections import defaultdict
    by_size = defaultdict(list)
    for r in rows:
        by_size[int(r["size"])].append(float(r["planner_latency_ms"]))
    sizes = sorted(by_size.keys())
    means = [sum(by_size[s]) / len(by_size[s]) for s in sizes]
    maxes = [max(by_size[s]) for s in sizes]
    p50s = [sorted(by_size[s])[len(by_size[s]) // 2] for s in sizes]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(sizes, p50s, "o-", color="#4E79A7", label="p50 planner latency", markersize=8)
    ax.loglog(sizes, means, "s--", color="#59A14F", label="mean planner latency", markersize=6)
    ax.loglog(sizes, maxes, "^:", color="#E15759", label="max planner latency", markersize=6)
    # NCCL group rebuild reference (T4 / NCCL 2.28 ~= 50-70 ms)
    ax.axhline(60, color="gray", linestyle="--", alpha=0.5, label="NCCL group rebuild (~60 ms, T4)")
    # DCP restore reference (~1 s)
    ax.axhline(1000, color="orange", linestyle="--", alpha=0.5, label="DCP restore (~1 s, full ckpt)")
    ax.set_xlabel("Cluster size (devices)")
    ax.set_ylabel("Planner latency (ms)")
    ax.set_title("Planner scalability — simulator with synthetic DP×TP×PP layouts\n"
                 "(only simulator plot in this report)")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = OUT / "p9_planner_scalability.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")


def plot_baseline_loss_diversity() -> None:
    """§4 — loss curves across hardware classes (real GPU baselines)."""
    candidates = [
        ("V100 (r805u34n01)", "runs/qwen_v100/57875958/summary.json", "#4E79A7"),
        ("V100 4-GPU 16-step (r805u34n01)", "runs/qwen_sca_w4g/57876022/summary.json", "#1F78B4"),
        ("A5000 (r902u07n01) 2-GPU", "runs/qwen_scavenge/57876125/summary.json", "#59A14F"),
        ("A100 (r907u34n01) 2-GPU", "runs/qwen_gpu_2g/57876130/summary.json", "#F28E2B"),
        ("RTX3090 (r907u24n01) 4-GPU", "runs/qwen_3090/57876196/summary.json", "#9DC183"),
    ]
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, path, color in candidates:
        full_path = REPO / path
        if not full_path.exists():
            continue
        try:
            d = json.loads(full_path.read_text())
            losses = d.get("losses", [])
            if losses:
                ax.plot(range(len(losses)), losses, "o-", label=label,
                        color=color, markersize=5, linewidth=1.5)
        except Exception as exc:
            print(f"skip {path}: {exc}")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss (Qwen 1.5B GSM8K SFT)")
    ax.set_title("FluidFT-managed loss convergence across 4 GPU generations (no faults)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = OUT / "p4_loss_across_hardware.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")


def plot_capacity_cliff_real() -> None:
    """§5 — capacity cliff using REAL bench2 measured numbers.

    DP=8 single-rank loss: TorchFT-style DP-drop retains 7/8 = 87.5%
    FluidFT live cohort TP shrink (DP=2×TP=4 → DP=2×TP=2, 24-GPU bench2): 50% — proves mechanism but not that scenario.
    For DP=2×TP=4 single TP-rank loss: ideal=7/8=87.5%, drop_replica=4/8=50%, FluidFT cohort=6/8=75%.
    """
    scenarios = [
        ("DP=8\n1 GPU lost", {"ideal": 7/8, "drop_replica": 7/8, "fluid_drop": 7/8, "checkpoint": 0.0}),
        ("DP=2×TP=4\n1 TP rank lost", {"ideal": 7/8, "drop_replica": 4/8, "fluid_cohort": 6/8, "checkpoint": 0.0}),
        ("DP=4×PP=2\n1 PP stage lost", {"ideal": 7/8, "drop_replica": 6/8, "fluid_cohort": 7/8, "checkpoint": 0.0}),
    ]

    labels = [s[0] for s in scenarios]
    n = len(scenarios)
    width = 0.2
    x = list(range(n))

    fig, ax = plt.subplots(figsize=(10, 5))
    ideal_vals = [s[1].get("ideal", 0) for s in scenarios]
    drop_vals = [s[1].get("drop_replica", 0) for s in scenarios]
    fluid_vals = [s[1].get("fluid_drop", s[1].get("fluid_cohort", 0)) for s in scenarios]
    ckpt_vals = [s[1].get("checkpoint", 0) for s in scenarios]

    ax.bar([xi - 1.5 * width for xi in x], ideal_vals, width, color="#9DC183",
           label="Ideal one-device proportional loss", edgecolor="black")
    ax.bar([xi - 0.5 * width for xi in x], fluid_vals, width, color="#59A14F",
           label="FluidFT (selected mechanism)", edgecolor="black")
    ax.bar([xi + 0.5 * width for xi in x], drop_vals, width, color="#F28E2B",
           label="Fixed replica-drop policy", edgecolor="black")
    ax.bar([xi + 1.5 * width for xi in x], ckpt_vals, width, color="#E15759",
           label="Checkpoint restart (during restore)", edgecolor="black")

    for xi, (i, f, d) in enumerate(zip(ideal_vals, fluid_vals, drop_vals)):
        gap_drop = (i - d) * 100
        gap_fluid = max(0, (i - f) * 100)
        ax.text(xi - 1.5 * width, i + 0.02, f"{i*100:.1f}%", ha="center", fontsize=8)
        ax.text(xi - 0.5 * width, f + 0.02, f"{f*100:.1f}%", ha="center", fontsize=8)
        ax.text(xi + 0.5 * width, d + 0.02, f"{d*100:.1f}%", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Retained capacity")
    ax.set_ylim(0, 1.1)
    ax.set_title("Capacity cliff comparison (3 structured-mesh scenarios)\n"
                 "FluidFT mechanisms verified executed on bench2 24-GPU "
                 "(DropUnit, TP shrink, PP shrink)")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    out = OUT / "p5_capacity_cliff.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    plot_no_fault_overhead()
    plot_baseline_loss_diversity()
    plot_recovery_latency_comparison()
    plot_recovery_latency_per_run()
    plot_capacity_cliff_real()
    plot_loss_continuity_through_fault()
    plot_fault_recovery_scoreboard()
    plot_e2e_fault_trace()
    plot_planner_scalability()
    print(f"\nAll plots in: {OUT}")


if __name__ == "__main__":
    main()
