"""Create root-level FluidFT results artifacts.

Outputs:
    results/recovery_arrangements.md
    results/recovery_arrangements.csv

The table combines:
    * TP-only recovery sweep: DP=1, PP=1, TP=4
    * DP-aware recovery sweep: DP=2, PP=1, TP=3

PP is included explicitly so later PP>1 sweeps can append rows without
changing the report schema. The currently measured rows all use PP=1.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TP_JSON = ROOT / "tests/fluidft_seam/results/sweep.jsonl"
DEFAULT_DP_JSON = ROOT / "tests/fluidft_seam/results/dp_sweep.jsonl"
DEFAULT_ARR_JSON = ROOT / "tests/fluidft_seam/results/arrangement_sweep.jsonl"
DEFAULT_OUTDIR = ROOT / "results"
PLOTS = [
    "latency.png",
    "speedup.png",
    "batched_vs_pertensor.png",
    "dp_latency.png",
    "dp_speedup.png",
]


def _group_jsonl(path: Path) -> dict[str, dict[str, dict]]:
    grouped: dict[str, dict[str, dict]] = defaultdict(dict)
    if not path.exists():
        return grouped
    for line in path.read_text().splitlines():
        record = json.loads(line)
        grouped[record["tag"]][record["kind"]] = record
    return grouped


def _continuity(record: dict[str, dict]) -> float:
    trajectory = record.get("trajectory")
    if trajectory is None:
        return float("nan")
    if "continuity_ratio" in trajectory:
        return float(trajectory["continuity_ratio"])
    pre = trajectory.get("pre", [])
    post = trajectory.get("post", [])
    if len(pre) < 2 or not post:
        return float("nan")
    pre_delta = pre[-1] - pre[-2]
    post_delta = post[0] - pre[-1]
    return post_delta / pre_delta if pre_delta else float("nan")


def _split_tag(tag: str, default_mode: str) -> tuple[str, str]:
    if "::" in tag:
        config, mode = tag.split("::", 1)
        return config, mode
    return tag, default_mode


def load_tp_rows(path: Path) -> list[dict]:
    rows = []
    for tag, parts in _group_jsonl(path).items():
        if not {"timing", "verify", "trajectory"}.issubset(parts):
            continue
        timing = parts["timing"]
        verify = parts["verify"]
        config, mode = _split_tag(tag, timing.get("mode", "per-tensor"))
        tp = 4
        model_bytes = int(timing["total_bytes"])
        payload_bytes = model_bytes
        recovered_bytes = model_bytes / tp
        latency_ms = float(timing["reshard_ms"])
        disk_ms = float(timing["ckpt_ms"])
        rows.append(
            {
                "suite": "tp-only",
                "config": config,
                "dp": 1,
                "pp": 1,
                "tp": tp,
                "mesh": "[0,1,2,3] -> [0,1,2,4]",
                "placement": "Shard(1)",
                "mode": mode,
                "hard_failure": "no",
                "layers": int(timing["num_layers"]),
                "shape": f"{timing['H']}x{timing['W']}",
                "model_state_gb": model_bytes / 1e9,
                "recovered_shard_gb": recovered_bytes / 1e9,
                "network_payload_gb": payload_bytes / 1e9,
                "latency_ms": latency_ms,
                "disk_ms": disk_ms,
                "speedup_vs_disk": disk_ms / latency_ms,
                "payload_gbps": (payload_bytes / 1e9) / (latency_ms / 1000),
                "drift": float(verify["drift_p"]),
                "continuity": _continuity(parts),
                "note": "Controlled failover; failed TP rank participates long enough to publish state.",
            }
        )
    return rows


def load_dp_rows(path: Path) -> list[dict]:
    rows = []
    for tag, parts in _group_jsonl(path).items():
        if not {"timing", "verify", "trajectory"}.issubset(parts):
            continue
        timing = parts["timing"]
        verify = parts["verify"]
        config, mode = _split_tag(tag, timing.get("mode", "unknown"))
        dp = int(timing["dp"])
        tp = int(timing["tp"])
        model_bytes = int(timing["total_bytes"])
        recovered_bytes = model_bytes / tp
        if mode == "dp-peer":
            payload_bytes = recovered_bytes
            hard_failure = "yes"
            note = "Hard-failure path; matching DP peer broadcasts the local shard."
        else:
            payload_bytes = model_bytes
            hard_failure = "no"
            note = "Generic controlled-failover bridge; materializes full tensors."
        latency_ms = float(timing["recover_ms"])
        disk_ms = float(timing["ckpt_ms"])
        rows.append(
            {
                "suite": "dp-aware",
                "config": config,
                "dp": dp,
                "pp": 1,
                "tp": tp,
                "mesh": "[[0,1,2],[3,4,5]] -> [[0,1,6],[3,4,5]]",
                "placement": "Replicate(), Shard(1)",
                "mode": mode,
                "hard_failure": hard_failure,
                "layers": int(timing["num_layers"]),
                "shape": f"{timing['H']}x{timing['W']}",
                "model_state_gb": model_bytes / 1e9,
                "recovered_shard_gb": recovered_bytes / 1e9,
                "network_payload_gb": payload_bytes / 1e9,
                "latency_ms": latency_ms,
                "disk_ms": disk_ms,
                "speedup_vs_disk": disk_ms / latency_ms,
                "payload_gbps": (payload_bytes / 1e9) / (latency_ms / 1000),
                "drift": float(verify["drift_p"]),
                "continuity": _continuity(parts),
                "note": note,
            }
        )
    return rows


def load_arrangement_rows(path: Path) -> list[dict]:
    rows = []
    for tag, parts in _group_jsonl(path).items():
        if not {"timing", "verify", "trajectory"}.issubset(parts):
            continue
        timing = parts["timing"]
        verify = parts["verify"]
        trajectory = parts["trajectory"]
        dp = int(timing["dp"])
        pp = int(timing["pp"])
        tp = int(timing["tp"])
        model_bytes = int(timing["total_bytes"])
        recovered_bytes = float(timing["recovered_bytes"])
        latency_ms = float(timing["recover_ms"])
        disk_ms = float(timing["ckpt_ms"])
        rows.append(
            {
                "suite": "arrangement-matrix",
                "config": tag,
                "dp": dp,
                "pp": pp,
                "tp": tp,
                "mesh": f"DP={dp}, PP={pp}, TP={tp}; failed={timing['failed_rank']} -> spare={timing['spare_rank']}",
                "placement": "PP-stage local, DP-replicated, TP-sharded",
                "mode": "dp-peer",
                "hard_failure": "yes",
                "layers": int(timing["num_layers"]),
                "shape": f"{timing['H']}x{timing['W']}",
                "model_state_gb": model_bytes / 1e9,
                "recovered_shard_gb": recovered_bytes / 1e9,
                "network_payload_gb": recovered_bytes / 1e9,
                "latency_ms": latency_ms,
                "disk_ms": disk_ms,
                "speedup_vs_disk": disk_ms / latency_ms,
                "payload_gbps": (recovered_bytes / 1e9) / (latency_ms / 1000),
                "drift": float(verify["drift_p"]),
                "continuity": float(trajectory["continuity"]),
                "note": "Hard-failure DP-peer matrix; failed rank is not in the recovery collective.",
            }
        )
    return rows


def _fmt(x: float, digits: int = 2) -> str:
    if x != x:
        return "n/a"
    return f"{x:.{digits}f}"


def _write_csv(rows: list[dict], path: Path) -> None:
    fields = [
        "suite",
        "config",
        "dp",
        "pp",
        "tp",
        "mode",
        "hard_failure",
        "layers",
        "shape",
        "model_state_gb",
        "recovered_shard_gb",
        "network_payload_gb",
        "latency_ms",
        "disk_ms",
        "speedup_vs_disk",
        "payload_gbps",
        "drift",
        "continuity",
        "mesh",
        "placement",
        "note",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(rows: list[dict], path: Path) -> None:
    dp_peer = [r for r in rows if r["mode"] == "dp-peer"]
    tp_batched = [
        r for r in rows if r["suite"] == "tp-only" and r["mode"] == "batched"
    ]
    lines = [
        "# FluidFT Recovery Results by Parallelism Arrangement",
        "",
        "This table consolidates the measured recovery experiments into one root-level artifact.",
        "",
        "- `DP=1, PP=1, TP=4`: TP-only cross-mesh recovery. This is a controlled-failover case: the outgoing TP rank participates long enough to publish state.",
        "- `DP=2, PP=1, TP=3`: DP-aware recovery. The `dp-peer` mode is the hard-failure case: the failed rank does not participate because the matching DP peer already has the same TP shard.",
        "- The `arrangement-matrix` rows vary DP/PP/TP directly using PP-stage-local tensors: a tensor belongs to one pipeline stage, is replicated across DP, and is sharded across TP.",
        "",
        "## Headline Rows",
        "",
    ]
    if dp_peer:
        best = max(dp_peer, key=lambda r: r["recovered_shard_gb"])
        lines.append(
            f"- Largest hard-failure DP-peer recovery: **{best['recovered_shard_gb']:.2f} GB** local AdamW shard in **{best['latency_ms']:.2f} ms** "
            f"({best['speedup_vs_disk']:.1f}x vs disk, drift {best['drift']:.1e})."
        )
    matrix = [r for r in rows if r["suite"] == "arrangement-matrix"]
    if matrix:
        best = max(matrix, key=lambda r: r["recovered_shard_gb"])
        fastest = min(matrix, key=lambda r: r["latency_ms"])
        lines.append(
            f"- Arrangement matrix: **{len(matrix)} measured DP/PP/TP combos**; "
            f"largest recovered shard **{best['recovered_shard_gb']:.2f} GB** "
            f"(DP={best['dp']}, PP={best['pp']}, TP={best['tp']}) in "
            f"**{best['latency_ms']:.2f} ms**; fastest combo "
            f"**{fastest['latency_ms']:.2f} ms**."
        )
    if tp_batched:
        best = max(tp_batched, key=lambda r: r["model_state_gb"])
        lines.append(
            f"- Largest TP-only batched bridge recovery: **{best['model_state_gb']:.2f} GB** global AdamW state in **{best['latency_ms']:.2f} ms** "
            f"({best['speedup_vs_disk']:.1f}x vs disk, drift {best['drift']:.1e})."
        )
    lines.extend(
        [
            "",
            "## Combined Table",
            "",
            "| suite | DP | PP | TP | mode | hard fail? | layers | shape | model state GB | recovered shard GB | network payload GB | latency ms | disk ms | speedup | payload GB/s | drift | continuity |",
            "|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['suite']} | {row['dp']} | {row['pp']} | {row['tp']} | "
            f"{row['mode']} | {row['hard_failure']} | {row['layers']} | "
            f"{row['shape']} | {_fmt(row['model_state_gb'])} | "
            f"{_fmt(row['recovered_shard_gb'])} | {_fmt(row['network_payload_gb'])} | "
            f"{_fmt(row['latency_ms'])} | {_fmt(row['disk_ms'])} | "
            f"{_fmt(row['speedup_vs_disk'], 1)}x | {_fmt(row['payload_gbps'], 1)} | "
            f"{row['drift']:.1e} | {_fmt(row['continuity'], 4)} |"
        )
    lines.extend(
        [
            "",
            "## Definitions",
            "",
            "- `model state GB`: global AdamW state for one model replica (`param + exp_avg + exp_avg_sq`).",
            "- `recovered shard GB`: logical local state that must appear on the replacement rank after recovery.",
            "- `network payload GB`: bytes sent through the measured recovery path. For TP-only/generic bridge modes this is the full global state; for DP-peer this is only the local shard copied from the matching DP replica.",
            "- `latency ms`: measured recovery latency, excluding process startup and warmup.",
            "- `disk ms`: measured disk checkpoint/load baseline for the same logical recovery path.",
            "- `payload GB/s`: `network_payload_gb / latency_s`; this is a recovery-path effective rate, not a peak NCCL microbenchmark.",
            "",
            "## Plots",
            "",
            "- TP-only latency: ![TP-only latency](latency.png)",
            "- TP-only speedup: ![TP-only speedup](speedup.png)",
            "- TP-only batched gain: ![Batched vs per-tensor](batched_vs_pertensor.png)",
            "- DP-aware latency: ![DP latency](dp_latency.png)",
            "- DP-aware speedup: ![DP speedup](dp_speedup.png)",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp-json", type=Path, default=DEFAULT_TP_JSON)
    parser.add_argument("--dp-json", type=Path, default=DEFAULT_DP_JSON)
    parser.add_argument("--arr-json", type=Path, default=DEFAULT_ARR_JSON)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = parser.parse_args()

    rows = (
        load_tp_rows(args.tp_json)
        + load_dp_rows(args.dp_json)
        + load_arrangement_rows(args.arr_json)
    )
    rows.sort(
        key=lambda r: (
            r["dp"],
            r["pp"],
            r["tp"],
            r["model_state_gb"],
            r["config"],
            r["mode"],
        )
    )

    args.outdir.mkdir(parents=True, exist_ok=True)
    _write_csv(rows, args.outdir / "recovery_arrangements.csv")
    _write_markdown(rows, args.outdir / "recovery_arrangements.md")

    source_plot_dir = ROOT / "tests/fluidft_seam/results"
    for plot in PLOTS:
        source = source_plot_dir / plot
        if source.exists():
            shutil.copy2(source, args.outdir / plot)

    print(f"wrote {len(rows)} rows to {args.outdir}")


if __name__ == "__main__":
    main()
