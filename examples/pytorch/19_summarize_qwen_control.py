"""Summarize Qwen control-plane JSONL runs by framework/run id."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def _load(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _gap(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    return median(b - a for a, b in zip(values, values[1:]))


def summarize(path: Path) -> dict:
    rows = _load(path)
    by_run: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_run[str(row.get("run_id", "unknown"))].append(row)

    runs = {}
    for run_id, events in sorted(by_run.items()):
        frameworks = [e.get("framework") for e in events if e.get("framework")]
        framework = next((f for f in frameworks if f), run_id.rsplit("-", 1)[-1])
        metrics = [e for e in events if e.get("kind") == "metric_step"]
        metrics.sort(key=lambda e: (e.get("step", -1), e.get("timestamp", 0)))
        eval_metrics = [e for e in events if e.get("kind") == "metric_eval"]
        eval_metrics.sort(key=lambda e: (e.get("step", -1), e.get("timestamp", 0)))
        ready = [e for e in events if e.get("kind") == "trainer_ready"]
        complete = [e for e in events if e.get("kind") == "trainer_complete"]
        exits = [e for e in events if e.get("kind") == "trainer_exited"]
        faults = [e for e in events if e.get("kind") == "fault_injected"]
        observed = [e for e in events if e.get("kind") == "failure_observed"]
        requests = [e for e in events if e.get("kind") == "recovery_requested"]
        plans = [e for e in events if e.get("kind") == "recovery_planned"]
        commits = [e for e in events if e.get("kind") == "transition_committed"]
        commands = [e for e in events if e.get("kind") == "sidecar_command"]
        registrations = [
            e for e in events if e.get("kind") == "rank_registered" and e.get("rank") is not None
        ]
        pids_by_rank: dict[int, set[int]] = defaultdict(set)
        for event in registrations:
            if event.get("pid") is not None:
                pids_by_rank[int(event["rank"])].add(int(event["pid"]))
        worker_generations = max((len(pids) for pids in pids_by_rank.values()), default=0)

        metric_ts = [float(e["timestamp"]) for e in metrics if "timestamp" in e]
        first_ts = min((float(e["timestamp"]) for e in events if "timestamp" in e), default=None)
        last_ts = max((float(e["timestamp"]) for e in events if "timestamp" in e), default=None)
        ready_ts = min((float(e["timestamp"]) for e in ready), default=None)
        fault_ts = min((float(e["timestamp"]) for e in faults), default=None)
        observed_ts = min((float(e["timestamp"]) for e in observed), default=None)
        request_ts = min((float(e["timestamp"]) for e in requests), default=None)
        plan_ts = min((float(e["timestamp"]) for e in plans), default=None)
        commit_ts = min((float(e["timestamp"]) for e in commits), default=None)
        complete_ts = min((float(e["timestamp"]) for e in complete), default=None)
        final_metric = metrics[-1] if metrics else {}
        first_metric = metrics[0] if metrics else {}
        first_eval = eval_metrics[0] if eval_metrics else {}
        final_eval = eval_metrics[-1] if eval_metrics else {}
        exit_codes = {
            str(e.get("rank")): e.get("exit_code")
            for e in exits
            if e.get("rank") is not None
        }
        runs[run_id] = {
            "framework": framework,
            "events": len(events),
            "registered_ranks": sorted(
                {
                    int(e["rank"])
                    for e in registrations
                }
            ),
            "worker_generations": worker_generations,
            "observed_restarts": max(0, worker_generations - 1),
            "unique_rank_pids": {
                str(rank): sorted(pids) for rank, pids in sorted(pids_by_rank.items())
            },
            "ready_ranks": sorted(
                {
                    int(e["rank"])
                    for e in ready
                    if e.get("rank") is not None
                }
            ),
            "metric_count": len(metrics),
            "final_step": final_metric.get("step"),
            "initial_loss": first_metric.get("loss"),
            "final_loss": final_metric.get("loss"),
            "loss_delta": (
                final_metric.get("loss") - first_metric.get("loss")
                if first_metric.get("loss") is not None and final_metric.get("loss") is not None
                else None
            ),
            "eval_count": len(eval_metrics),
            "initial_eval_loss": first_eval.get("eval_loss"),
            "final_eval_loss": final_eval.get("eval_loss"),
            "eval_loss_delta": (
                final_eval.get("eval_loss") - first_eval.get("eval_loss")
                if first_eval.get("eval_loss") is not None and final_eval.get("eval_loss") is not None
                else None
            ),
            "initial_eval_token_accuracy": first_eval.get("eval_token_accuracy"),
            "final_eval_token_accuracy": final_eval.get("eval_token_accuracy"),
            "eval_token_accuracy_delta": (
                final_eval.get("eval_token_accuracy") - first_eval.get("eval_token_accuracy")
                if (
                    first_eval.get("eval_token_accuracy") is not None
                    and final_eval.get("eval_token_accuracy") is not None
                )
                else None
            ),
            "median_step_gap_s": _gap(metric_ts),
            "ready_to_first_metric_s": (
                metric_ts[0] - ready_ts if ready_ts is not None and metric_ts else None
            ),
            "fault_to_next_metric_s": _fault_to_next_metric(fault_ts, metric_ts),
            "fault_to_observed_s": (
                observed_ts - fault_ts if fault_ts is not None and observed_ts is not None else None
            ),
            "observed_to_requested_s": (
                request_ts - observed_ts
                if observed_ts is not None and request_ts is not None
                else None
            ),
            "requested_to_planned_s": (
                plan_ts - request_ts if request_ts is not None and plan_ts is not None else None
            ),
            "planned_to_committed_s": (
                commit_ts - plan_ts if plan_ts is not None and commit_ts is not None else None
            ),
            "committed_to_next_metric_s": _fault_to_next_metric(commit_ts, metric_ts),
            "planning_elapsed_ms": (
                float(plans[0].get("planning_elapsed_ms"))
                if plans and plans[0].get("planning_elapsed_ms") is not None
                else None
            ),
            "completed": bool(complete),
            "trainer_elapsed_s": (
                float(complete[0].get("elapsed"))
                if complete and complete[0].get("elapsed") is not None
                else None
            ),
            "wall_event_span_s": (
                last_ts - first_ts if first_ts is not None and last_ts is not None else None
            ),
            "fault_ranks": sorted({int(e["rank"]) for e in faults if e.get("rank") is not None}),
            "sidecar_commands": [
                {"rank": e.get("rank"), "command": e.get("command"), "signal": e.get("signal")}
                for e in commands
            ],
            "exit_codes": exit_codes,
            "failed_after_restarts": bool(
                not complete and worker_generations > 1 and any(code for code in exit_codes.values())
            ),
        }
    return {"path": str(path), "runs": runs}


def _fault_to_next_metric(fault_ts: float | None, metric_ts: list[float]) -> float | None:
    if fault_ts is None:
        return None
    for ts in metric_ts:
        if ts >= fault_ts:
            return ts - fault_ts
    return None


def _write_markdown(summary: dict, path: Path) -> None:
    lines = [
        "# Qwen Control Benchmark Summary",
        "",
        f"Source: `{summary['path']}`",
        "",
        "| run | framework | status | generations | metrics | evals | final step | loss delta | eval loss delta | eval acc delta | plan ms | fault to next metric | commit to next metric | exits |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for run_id, item in summary["runs"].items():
        fault_gap = item["fault_to_next_metric_s"]
        fault_gap_s = "" if fault_gap is None else f"{fault_gap:.3f}s"
        loss_delta = "" if item["loss_delta"] is None else f"{float(item['loss_delta']):+.4f}"
        eval_loss_delta = (
            "" if item["eval_loss_delta"] is None else f"{float(item['eval_loss_delta']):+.4f}"
        )
        eval_acc_delta = (
            ""
            if item["eval_token_accuracy_delta"] is None
            else f"{float(item['eval_token_accuracy_delta']):+.4f}"
        )
        plan_ms = (
            "" if item["planning_elapsed_ms"] is None else f"{float(item['planning_elapsed_ms']):.3f}"
        )
        commit_gap = item["committed_to_next_metric_s"]
        commit_gap_s = "" if commit_gap is None else f"{commit_gap:.3f}s"
        if item["completed"]:
            status = "completed"
        elif item["failed_after_restarts"]:
            status = "failed_after_restarts"
        else:
            status = "incomplete"
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{run_id}`",
                    str(item["framework"]),
                    status,
                    str(item["worker_generations"]),
                    str(item["metric_count"]),
                    str(item["eval_count"]),
                    str(item["final_step"]),
                    loss_delta,
                    eval_loss_delta,
                    eval_acc_delta,
                    plan_ms,
                    fault_gap_s,
                    commit_gap_s,
                    json.dumps(item["exit_codes"], sort_keys=True),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n")


def _write_csv(summary: dict, path: Path) -> None:
    fields = [
        "run",
        "framework",
        "completed",
        "worker_generations",
        "metric_count",
        "eval_count",
        "final_step",
        "loss_delta",
        "eval_loss_delta",
        "eval_token_accuracy_delta",
        "planning_elapsed_ms",
        "fault_to_next_metric_s",
        "committed_to_next_metric_s",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for run_id, item in summary["runs"].items():
            writer.writerow(
                {
                    "run": run_id,
                    "framework": item["framework"],
                    "completed": item["completed"],
                    "worker_generations": item["worker_generations"],
                    "metric_count": item["metric_count"],
                    "eval_count": item["eval_count"],
                    "final_step": item["final_step"],
                    "loss_delta": item["loss_delta"],
                    "eval_loss_delta": item["eval_loss_delta"],
                    "eval_token_accuracy_delta": item["eval_token_accuracy_delta"],
                    "planning_elapsed_ms": item["planning_elapsed_ms"],
                    "fault_to_next_metric_s": item["fault_to_next_metric_s"],
                    "committed_to_next_metric_s": item["committed_to_next_metric_s"],
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl")
    parser.add_argument("--out-dir", default="runs/qwen_control")
    args = parser.parse_args()

    src = Path(args.jsonl)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(src)
    stem = src.stem
    json_path = out_dir / f"{stem}_summary.json"
    md_path = out_dir / f"{stem}_summary.md"
    csv_path = out_dir / f"{stem}_summary.csv"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    _write_markdown(summary, md_path)
    _write_csv(summary, csv_path)
    print(json_path)
    print(md_path)
    print(csv_path)


if __name__ == "__main__":
    main()
