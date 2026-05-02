"""Analyze a chaos soak (multiple kills + rejoins) against a matched no-fault
baseline and emit ``08_chaos_soak.png`` plus a JSON metrics summary.

Inputs are two run directories produced by:
  - ``benchmarks/chaos/chaos_driver.py``    (chaos run)
  - ``benchmarks/chaos/run_baseline.py``    (matched no-fault baseline)

The figure has two stacked panels: cumulative committed-step progress over
wall time (chaos pauses on each kill, baseline is smooth) and rank-0 loss
versus step index for both runs, with chaos kill events marked.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return out


def collect_step_events(run_dir: Path, world: int) -> list[dict]:
    """Return all ``step_committed`` events across all ranks, deduped by step
    (first observation wins; that gives us the wall-clock at which the cohort
    actually committed each unique step). Sorted by ``ts``.
    """
    seen: dict[int, dict] = {}
    for r in range(world):
        for e in _read_jsonl(run_dir / f"rank_{r}.jsonl"):
            if e.get("event") != "step_committed":
                continue
            s = int(e.get("step", -1))
            if s < 0:
                continue
            if s not in seen or float(e.get("ts", 0)) < float(seen[s].get("ts", 0)):
                seen[s] = e
    return sorted(seen.values(), key=lambda x: float(x.get("ts", 0)))


def collect_kill_events(run_dir: Path) -> list[dict]:
    """Chaos kill events with paired recovery-latency observations."""
    events = _read_jsonl(run_dir / "chaos.jsonl")
    kills: list[dict] = []
    latencies: dict[int, float] = {}
    for e in events:
        if e.get("event") == "chaos_kill_summary":
            kills.append({
                "kill_index": int(e.get("kill_index", 0)),
                "victim": int(e.get("victim", -1)),
                "step_at_kill": int(e.get("step_at_kill", 0)),
                "ts": float(e.get("ts", 0)),
                "wall_s": float(e.get("wall_s", 0)),
            })
        if e.get("event") == "recovery_latency_observed":
            latencies[int(e.get("kill_index", 0))] = float(e.get("latency_s", 0))
    for k in kills:
        k["latency_s"] = latencies.get(k["kill_index"])
    return kills


def first_step_ts(events: list[dict]) -> float | None:
    return float(events[0]["ts"]) if events else None


def metrics(run_dir: Path, world: int) -> dict:
    steps = collect_step_events(run_dir, world)
    kills = collect_kill_events(run_dir)
    t0 = first_step_ts(steps)
    if t0 is None:
        return {"committed_steps": 0, "wall_s": 0.0, "kills": kills}
    last_ts = float(steps[-1]["ts"])
    walls = [float(s["ts"]) - t0 for s in steps]
    losses = [float(s.get("loss", float("nan"))) for s in steps]
    step_indices = [int(s["step"]) for s in steps]
    return {
        "committed_steps": len(steps),
        "max_step": max(step_indices),
        "wall_s": last_ts - t0,
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "kills": kills,
        "kill_count": len(kills),
        "mean_recovery_s": float(np.mean(
            [k["latency_s"] for k in kills if k.get("latency_s") is not None]
        )) if any(k.get("latency_s") is not None for k in kills) else None,
        "_walls": walls,
        "_losses": losses,
        "_step_indices": step_indices,
        "_t0": t0,
    }


def plot(chaos: dict, baseline: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 8.5),
                              gridspec_kw={"height_ratios": [1.0, 1.2]})
    ax_prog, ax_loss = axes

    def step_progression(m: dict) -> tuple[np.ndarray, np.ndarray]:
        if not m.get("_walls"):
            return np.array([]), np.array([])
        walls = np.array(m["_walls"])
        cum = np.arange(1, len(walls) + 1)
        return walls, cum

    cw, cp = step_progression(chaos)
    bw, bp = step_progression(baseline)
    if len(bw):
        ax_prog.plot(bw, bp, color="#2ca02c", linewidth=2.0,
                     label=f"No-fault baseline ({len(bp)} steps in {bw[-1]:.0f}s)")
    if len(cw):
        ax_prog.plot(cw, cp, color="#1f77b4", linewidth=2.0,
                     label=f"Chaos soak ({len(cp)} steps in {cw[-1]:.0f}s, {chaos['kill_count']} kills)")
    for k in chaos.get("kills", []):
        x = k.get("wall_s")
        if x is None:
            continue
        ax_prog.axvline(x, color="#d62728", linestyle="--", alpha=0.5,
                        linewidth=1.0)
    ax_prog.set_xlabel("Wall-clock seconds since first committed step")
    ax_prog.set_ylabel("Cumulative committed steps")
    ax_prog.set_title("Cumulative training progress — long Qwen 7B run on 8x H200, $DP=2 \\times TP=4$")
    ax_prog.grid(True, alpha=0.3)
    ax_prog.legend(loc="lower right", fontsize=10)

    if chaos.get("_step_indices"):
        ax_loss.plot(chaos["_step_indices"], chaos["_losses"],
                     color="#1f77b4", linewidth=1.2, marker="o", markersize=2.0,
                     alpha=0.85, label="Chaos soak")
    if baseline.get("_step_indices"):
        ax_loss.plot(baseline["_step_indices"], baseline["_losses"],
                     color="#2ca02c", linewidth=1.2, marker="s", markersize=2.0,
                     alpha=0.85, label="No-fault baseline")
    for k in chaos.get("kills", []):
        s = k.get("step_at_kill")
        if s is None:
            continue
        ax_loss.axvline(s, color="#d62728", linestyle="--", alpha=0.4,
                        linewidth=1.0)
    ax_loss.set_xlabel("Training step index")
    ax_loss.set_ylabel("Per-step loss (rank 0)")
    ax_loss.set_title("Loss trajectory across kills (red dashed lines = chaos kill events)")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(loc="upper right", fontsize=10)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--chaos-dir", required=True, type=Path)
    p.add_argument("--baseline-dir", required=True, type=Path)
    p.add_argument("--world", type=int, default=8)
    p.add_argument(
        "--out-figure", type=Path,
        default=Path(__file__).resolve().parents[2].parent
        / "new_thesis" / "figs" / "results" / "08_chaos_soak.png",
    )
    p.add_argument("--out-metrics", type=Path, default=None)
    args = p.parse_args()

    chaos = metrics(args.chaos_dir, args.world)
    baseline = metrics(args.baseline_dir, args.world)

    args.out_figure.parent.mkdir(parents=True, exist_ok=True)
    plot(chaos, baseline, args.out_figure)
    print(f"wrote {args.out_figure}")

    eff_goodput_chaos = chaos["committed_steps"] / chaos["wall_s"] if chaos.get("wall_s") else 0
    eff_goodput_base  = baseline["committed_steps"] / baseline["wall_s"] if baseline.get("wall_s") else 0
    summary = {
        "chaos": {k: v for k, v in chaos.items() if not k.startswith("_")},
        "baseline": {k: v for k, v in baseline.items() if not k.startswith("_")},
        "effective_goodput_chaos_steps_per_s": eff_goodput_chaos,
        "effective_goodput_baseline_steps_per_s": eff_goodput_base,
        "chaos_vs_baseline_goodput_ratio": (
            eff_goodput_chaos / eff_goodput_base if eff_goodput_base else None
        ),
    }
    metrics_path = args.out_metrics or (args.chaos_dir / "chaos_metrics.json")
    metrics_path.write_text(json.dumps(summary, indent=2))
    print(f"wrote {metrics_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
