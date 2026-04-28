"""Plot Qwen control-plane benchmark metrics from coordinator JSONL."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def _load(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    src = Path(args.jsonl)
    out = Path(args.out) if args.out else src.with_suffix(".png")
    rows = _load(src)
    by_run: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_run[str(row.get("run_id", "unknown"))].append(row)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"fluidft": "#1b9e77", "nvrx": "#d95f02", "torchft": "#7570b3"}
    fig, axes = plt.subplots(4, 1, figsize=(7.0, 7.5), constrained_layout=True)
    ax_loss, ax_eval_loss, ax_eval_acc, ax_recovery = axes

    recovery_labels = []
    recovery_values = []
    elapsed_values = []

    for run_id, events in sorted(by_run.items()):
        frameworks = [e.get("framework") for e in events if e.get("framework")]
        framework = next((f for f in frameworks if f), run_id.rsplit("-", 1)[-1])
        color = colors.get(str(framework), "#333333")
        metrics = sorted(
            [e for e in events if e.get("kind") == "metric_step"],
            key=lambda e: (e.get("step", -1), e.get("timestamp", 0)),
        )
        evals = sorted(
            [e for e in events if e.get("kind") == "metric_eval"],
            key=lambda e: (e.get("step", -1), e.get("timestamp", 0)),
        )
        faults = [e for e in events if e.get("kind") == "fault_injected"]
        completes = [e for e in events if e.get("kind") == "trainer_complete"]
        if metrics:
            steps = [int(e["step"]) for e in metrics]
            ax_loss.plot(steps, [float(e["loss"]) for e in metrics], marker="o", ms=2.5, lw=1.5, color=color, label=framework)
            fault_ts = min((float(e["timestamp"]) for e in faults), default=None)
            if fault_ts is not None:
                after_fault = next((e for e in metrics if float(e.get("timestamp", 0)) >= fault_ts), None)
                if after_fault is not None:
                    fault_step = int(after_fault["step"])
                    ax_loss.axvline(fault_step, color=color, ls="--", alpha=0.35, lw=1)
                    ax_loss.text(fault_step, ax_loss.get_ylim()[1], "fault", color=color, fontsize=7, va="top")
        if evals:
            steps = [int(e["step"]) for e in evals]
            ax_eval_loss.plot(steps, [float(e["eval_loss"]) for e in evals], marker="o", ms=3, lw=1.5, color=color, label=framework)
            ax_eval_acc.plot(steps, [float(e["eval_token_accuracy"]) for e in evals], marker="o", ms=3, lw=1.5, color=color, label=framework)
        if faults:
            fault_ts = min(float(e["timestamp"]) for e in faults)
            next_metric_ts = next(
                (float(e["timestamp"]) for e in metrics if float(e.get("timestamp", 0)) >= fault_ts),
                None,
            )
            if next_metric_ts is not None:
                recovery_labels.append(str(framework))
                recovery_values.append(next_metric_ts - fault_ts)
                elapsed_values.append(float(completes[0]["elapsed"]) if completes and completes[0].get("elapsed") is not None else 0.0)

    ax_loss.set_title("Qwen/GSM8K Training Loss")
    ax_loss.set_ylabel("loss")
    ax_loss.grid(True, alpha=0.2)
    ax_loss.legend(ncol=3, fontsize=8)

    ax_eval_loss.set_title("Held-out Validation Loss")
    ax_eval_loss.set_ylabel("eval loss")
    ax_eval_loss.grid(True, alpha=0.2)

    ax_eval_acc.set_title("Held-out Token Accuracy")
    ax_eval_acc.set_ylabel("accuracy")
    ax_eval_acc.set_xlabel("step")
    ax_eval_acc.grid(True, alpha=0.2)

    if recovery_labels:
        xs = range(len(recovery_labels))
        ax_recovery.bar(xs, recovery_values, color=[colors.get(x, "#333333") for x in recovery_labels], alpha=0.85)
        ax_recovery.set_xticks(list(xs), recovery_labels)
        ax_recovery.set_ylabel("seconds")
        ax_recovery.set_title("Fault to Next Training Metric")
        ax_recovery.grid(True, axis="y", alpha=0.2)
        for x, value in zip(xs, recovery_values):
            ax_recovery.text(x, value, f"{value:.1f}s", ha="center", va="bottom", fontsize=8)
    else:
        ax_recovery.set_axis_off()

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(out)


if __name__ == "__main__":
    main()
