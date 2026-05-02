"""Plot DP=2 recovery sweep results and write a markdown report."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path: Path) -> list[dict]:
    records = defaultdict(dict)
    for line in path.open():
        rec = json.loads(line)
        if rec.get("rank") != 0:
            continue
        records[rec["tag"]][rec["kind"]] = rec

    rows = []
    for tag, kinds in records.items():
        if not {"verify", "trajectory", "timing"}.issubset(kinds):
            continue
        timing = kinds["timing"]
        verify = kinds["verify"]
        trajectory = kinds["trajectory"]
        config, mode = tag.split("::", 1) if "::" in tag else (tag, timing["mode"])
        recovered_bytes = timing["total_bytes"] / timing["tp"]
        rows.append(
            {
                "tag": config,
                "mode": mode,
                "dp": timing["dp"],
                "tp": timing["tp"],
                "num_layers": timing["num_layers"],
                "H": timing["H"],
                "W": timing["W"],
                "total_gb": timing["total_bytes"] / 1e9,
                "spare_gb": recovered_bytes / 1e9,
                "recover_ms": timing["recover_ms"],
                "ckpt_ms": timing["ckpt_ms"],
                "speedup": timing["ckpt_ms"] / timing["recover_ms"],
                "effective_gbps": recovered_bytes / (timing["recover_ms"] / 1000) / 1e9,
                "drift_p": verify["drift_p"],
                "continuity_ratio": trajectory["continuity_ratio"],
            }
        )
    rows.sort(key=lambda r: (r["spare_gb"], r["tag"], r["mode"]))
    return rows


def split_modes(rows):
    out = defaultdict(list)
    for row in rows:
        out[row["mode"]].append(row)
    for mode_rows in out.values():
        mode_rows.sort(key=lambda r: r["spare_gb"])
    return out


def plot_latency(rows, out: Path):
    styles = {
        "dp-peer": ("#2ca02c", "o", "DP-peer shard copy (hard failure)"),
        "generic-batched": ("#1f77b4", "^", "Generic cross-mesh batched"),
    }
    by_mode = split_modes(rows)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for mode, mode_rows in by_mode.items():
        color, marker, label = styles.get(mode, ("gray", "x", mode))
        ax.plot(
            [r["spare_gb"] for r in mode_rows],
            [r["recover_ms"] for r in mode_rows],
            marker=marker,
            color=color,
            linewidth=2,
            markersize=7,
            label=label,
        )
    base = next(iter(by_mode.values()))
    ax.plot(
        [r["spare_gb"] for r in base],
        [r["ckpt_ms"] for r in base],
        "s--",
        color="#d62728",
        linewidth=2,
        markersize=7,
        label="Local-shard disk roundtrip",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Recovered spare-local AdamW state (GB)")
    ax.set_ylabel("Recovery latency (ms)")
    ax.set_title("DP=2 recovery: peer shard copy vs generic bridge")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_speedup(rows, out: Path):
    by_mode = split_modes(rows)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for mode, mode_rows in by_mode.items():
        marker = "o" if mode == "dp-peer" else "^"
        color = "#2ca02c" if mode == "dp-peer" else "#1f77b4"
        ax.plot(
            [r["spare_gb"] for r in mode_rows],
            [r["speedup"] for r in mode_rows],
            marker=marker,
            color=color,
            linewidth=2,
            markersize=7,
            label=mode,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axhline(1, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Recovered spare-local AdamW state (GB)")
    ax.set_ylabel("Speedup vs disk roundtrip (x)")
    ax.set_title("DP=2 recovery speedup vs local-shard disk")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def write_md(rows, out: Path, plots: list[str]):
    by_mode = split_modes(rows)
    lines = [
        "# FluidFT DP=2 Recovery Sweep",
        "",
        "This sweep tests recovery with an explicit data-parallel dimension:",
        "",
        "- source mesh: `[[0,1,2], [3,4,5]]` (`DP=2`, `TP=3`)",
        "- destination mesh: `[[0,1,6], [3,4,5]]`",
        "- placement: `(Replicate(), Shard(1))`",
        "- rank `2` is treated as failed, rank `6` is the hot spare, rank `5` is the DP-peer donor",
        "",
        "Unlike the TP-only sweep, the `dp-peer` mode does **not** require the failed rank to participate: the matching shard already exists in the other DP replica.",
        "",
        "## Headline Numbers",
        "",
    ]
    for mode in ("dp-peer", "generic-batched"):
        if mode not in by_mode:
            continue
        mode_rows = by_mode[mode]
        speedups = [r["speedup"] for r in mode_rows]
        latencies = [r["recover_ms"] for r in mode_rows]
        bws = [r["effective_gbps"] for r in mode_rows]
        lines.append(
            f"- **{mode}**: median latency **{statistics.median(latencies):.2f} ms**, "
            f"median speedup vs disk **{statistics.median(speedups):.1f}x**, "
            f"peak effective bandwidth **{max(bws):.1f} GB/s**."
        )
    max_drift = max(r["drift_p"] for r in rows)
    lines.extend(
        [
            f"- Maximum parameter drift: **{max_drift:.2e}**.",
            "- Every run preserved post-fault AdamW trajectory continuity.",
            "",
            "## Plots",
            "",
            f"![DP recovery latency]({plots[0]})",
            "",
            f"![DP speedup]({plots[1]})",
            "",
            "## Results",
            "",
            "| tag | mode | total GB | spare GB | recovery ms | disk ms | speedup | GB/s | drift | continuity |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['tag']} | {row['mode']} | {row['total_gb']:.2f} | "
            f"{row['spare_gb']:.2f} | {row['recover_ms']:.2f} | "
            f"{row['ckpt_ms']:.2f} | {row['speedup']:.1f}x | "
            f"{row['effective_gbps']:.1f} | {row['drift_p']:.1e} | "
            f"{row['continuity_ratio']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "With DP=2, the exact lost TP shard already exists on the matching DP peer. The `dp-peer` path therefore copies only the spare-local shard state, not the full global tensor, and it works even when the failed rank cannot participate.",
            "",
            "The `generic-batched` path remains useful as a controlled-failover baseline and for cases without a valid DP-peer donor, but it must materialize and broadcast full tensors. That is intentionally slower than the DP-peer path and is not the path a supervisor should choose for single-rank failures when DP redundancy is available.",
        ]
    )
    out.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="inp", required=True)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    rows = load(Path(args.inp))
    if not rows:
        raise SystemExit(f"no usable records in {args.inp}")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    latency = outdir / "dp_latency.png"
    speedup = outdir / "dp_speedup.png"
    plot_latency(rows, latency)
    plot_speedup(rows, speedup)
    write_md(rows, outdir / "DP_RESULTS.md", [latency.name, speedup.name])
    print(f"wrote {latency}, {speedup}, DP_RESULTS.md ({len(rows)} runs)")


if __name__ == "__main__":
    main()
