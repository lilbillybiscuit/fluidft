"""Summarize FluidFT benchmark JSONL artifacts and optionally plot them."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
import json
from pathlib import Path
import time


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _summarize_control(path: Path) -> dict:
    rows = _load_jsonl(path)
    kinds = Counter(row.get("kind") for row in rows)
    steps = [row.get("step") for row in rows if row.get("kind") == "metric_step"]
    committed = [row for row in rows if row.get("kind") == "transition_committed"]
    applied = [row for row in rows if row.get("kind") == "transition_applied"]
    complete = [row for row in rows if row.get("kind") == "trainer_complete"]
    exited = [row for row in rows if row.get("kind") == "trainer_exited"]
    recovery_s = None
    if committed and applied:
        recovery_s = float(applied[0]["timestamp"]) - float(committed[0]["timestamp"])
    return {
        "path": str(path),
        "type": "control",
        "events": len(rows),
        "kinds": dict(kinds),
        "max_step": max(steps) if steps else None,
        "metric_steps": len(steps),
        "recovery_s": recovery_s,
        "completed_ranks": [row.get("rank") for row in complete],
        "exit_codes": {str(row.get("rank")): row.get("exit_code") for row in exited},
        "failed_rank": committed[0].get("payload", {}).get("failed_rank") if committed else None,
    }


def _summarize_dp_tp(path: Path) -> dict:
    rows = _load_jsonl(path)
    metrics = [row for row in rows if row.get("event") == "metric_step"]
    complete = [row for row in rows if row.get("event") == "complete"]
    return {
        "path": str(path),
        "type": "dp_tp_demo",
        "metric_steps": len(metrics),
        "max_step": max((row["step"] for row in metrics), default=None),
        "final_loss": metrics[-1]["loss"] if metrics else None,
        "elapsed_s": complete[-1]["elapsed_s"] if complete else None,
        "dp": complete[-1].get("dp") if complete else None,
        "tp": complete[-1].get("tp") if complete else None,
    }


def _summarize_reshard(path: Path) -> dict:
    rows = _load_jsonl(path)
    active = [row for row in rows if row.get("event") == "reshard_rank" and not row.get("dropped")]
    dropped = [row for row in rows if row.get("event") == "reshard_rank" and row.get("dropped")]
    max_diff = 0.0
    for row in active:
        max_diff = max(
            max_diff,
            float(row.get("col_max_diff", 0.0)),
            float(row.get("row_max_diff", 0.0)),
            float(row.get("bias_max_diff", 0.0)),
            float(row.get("optimizer_max_diff", 0.0)),
        )
    return {
        "path": str(path),
        "type": "tp_reshard",
        "survivors": len(active),
        "dropped": len(dropped),
        "max_diff": max_diff,
        "gather_s_max": max((float(row.get("gather_s", 0.0)) for row in active), default=None),
        "apply_s_max": max((float(row.get("apply_s", 0.0)) for row in active), default=None),
        "bytes_written": sum(int(row.get("stats", {}).get("bytes_written", 0)) for row in active),
    }


def _guess_type(path: Path, rows: list[dict]) -> str:
    if any("kind" in row for row in rows):
        return "control"
    events = {row.get("event") for row in rows}
    if "reshard_rank" in events:
        return "tp_reshard"
    if "metric_step" in events or "complete" in events:
        return "dp_tp_demo"
    return "unknown"


def _summarize(path: Path) -> dict:
    rows = _load_jsonl(path)
    kind = _guess_type(path, rows)
    if kind == "control":
        return _summarize_control(path)
    if kind == "tp_reshard":
        return _summarize_reshard(path)
    if kind == "dp_tp_demo":
        return _summarize_dp_tp(path)
    return {"path": str(path), "type": "unknown", "events": len(rows)}


def _write_markdown(summaries: list[dict], path: Path) -> None:
    rows = [
        "| artifact | type | key result | recovery/apply |",
        "| --- | --- | --- | ---: |",
    ]
    for item in summaries:
        name = Path(item["path"]).name
        if item["type"] == "control":
            key = f"max_step={item['max_step']} failed_rank={item['failed_rank']}"
            rec = "" if item["recovery_s"] is None else f"{item['recovery_s'] * 1000:.1f} ms"
        elif item["type"] == "tp_reshard":
            key = f"survivors={item['survivors']} dropped={item['dropped']} max_diff={item['max_diff']:.1e}"
            rec = "" if item["apply_s_max"] is None else f"{item['apply_s_max'] * 1000:.1f} ms"
        elif item["type"] == "dp_tp_demo":
            key = f"dp={item['dp']} tp={item['tp']} steps={item['metric_steps']} final_loss={item['final_loss']}"
            rec = "" if item["elapsed_s"] is None else f"{item['elapsed_s']:.1f} s"
        else:
            key = f"events={item.get('events', 0)}"
            rec = ""
        rows.append(f"| `{name}` | {item['type']} | {key} | {rec} |")
    path.write_text("\n".join(rows) + "\n")


def _write_csv(summaries: list[dict], path: Path) -> None:
    fields = [
        "artifact",
        "type",
        "metric_steps",
        "max_step",
        "final_loss",
        "recovery_s",
        "elapsed_s",
        "survivors",
        "dropped",
        "max_diff",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in summaries:
            writer.writerow(
                {
                    "artifact": item["path"],
                    "type": item["type"],
                    "metric_steps": item.get("metric_steps"),
                    "max_step": item.get("max_step"),
                    "final_loss": item.get("final_loss"),
                    "recovery_s": item.get("recovery_s"),
                    "elapsed_s": item.get("elapsed_s"),
                    "survivors": item.get("survivors"),
                    "dropped": item.get("dropped"),
                    "max_diff": item.get("max_diff"),
                }
            )


def _plot(summaries: list[dict], out_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    labels = []
    values = []
    for item in summaries:
        if item["type"] == "control" and item.get("recovery_s") is not None:
            labels.append(Path(item["path"]).stem)
            values.append(item["recovery_s"] * 1000)
        if item["type"] == "tp_reshard" and item.get("apply_s_max") is not None:
            labels.append(Path(item["path"]).stem + ":apply")
            values.append(item["apply_s_max"] * 1000)
    if not labels:
        return
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.2), 4))
    ax.bar(labels, values)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("FluidFT Recovery and Reshard Latency")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out_dir / "fluidft_latency_summary.png", dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--out-dir", default="runs/benchmark_report")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = [_summarize(Path(path)) for path in args.inputs]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    json_path = out_dir / f"summary_{stamp}.json"
    md_path = out_dir / f"summary_{stamp}.md"
    csv_path = out_dir / f"summary_{stamp}.csv"
    json_path.write_text(json.dumps({"summaries": summaries}, indent=2, sort_keys=True))
    _write_markdown(summaries, md_path)
    _write_csv(summaries, csv_path)
    _plot(summaries, out_dir)
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
