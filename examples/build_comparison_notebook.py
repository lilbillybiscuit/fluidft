from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def md(text: str):
    return nbf.v4.new_markdown_cell(text)


def code(text: str):
    return nbf.v4.new_code_cell(text)


def main():
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        md(
            """# Real Library Comparison

This notebook compares three backends using the **actual libraries**:

- `nvrx_ckpt_restart`: NVIDIA NVRx launched with `ft_launcher`
- `torchft_drop`: TorchFT launched with `torchft_lighthouse` plus per-replica `torchrun`
- `fluidft_planned`: fluidft's local planner-driven runtime benchmark

The comparison is intentionally split into:

1. **Common slices** that all three real backends can support cleanly
2. **fluidft-only slices** for scenarios the other libraries do not implement directly
"""
        )
    )

    cells.append(
        code(
            """from pathlib import Path
import hashlib
import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from IPython.display import Markdown, display

from examples.compare_all_frameworks import run_one_run

sns.set_theme(style="whitegrid")

CACHE_DIR = Path("examples/.bench_cache_real")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

STRATEGIES = ["nvrx_ckpt_restart", "torchft_drop", "fluidft_planned"]
COMMON_STRATEGIES = ["nvrx_ckpt_restart", "torchft_drop", "fluidft_planned"]
SUPPORTED = {
    "nvrx_ckpt_restart": {"no_fault", "dp_loss"},
    "torchft_drop": {"no_fault", "dp_loss"},
    "fluidft_planned": {"no_fault", "dp_loss", "tp_loss", "multi_fault"},
}
DISPLAY = {
    "nvrx_ckpt_restart": "NVRx",
    "torchft_drop": "TorchFT",
    "fluidft_planned": "fluidft",
}
COLORS = {
    "nvrx_ckpt_restart": "#d62728",
    "torchft_drop": "#ff7f0e",
    "fluidft_planned": "#2ca02c",
}

WORLD_SIZE = min(8, torch.cuda.device_count())
assert WORLD_SIZE >= 2, "Need at least 2 GPUs for the real fault-injection paths"

DEFAULTS = {
    "world_size": WORLD_SIZE,
    "timeout_s": 900,
    "sample_util": True,
}

def _cache_name(strategy: str, model: str, scenario: str, overrides: dict) -> Path:
    payload = json.dumps(
        {"strategy": strategy, "model": model, "scenario": scenario, **overrides},
        sort_keys=True,
    ).encode()
    digest = hashlib.sha1(payload).hexdigest()[:12]
    return CACHE_DIR / f"{strategy}-{model}-{scenario}-{digest}.json"

def cached_run(*, strategy: str, model: str, scenario: str, **overrides) -> dict:
    merged = {**DEFAULTS, **overrides}
    cache_path = _cache_name(strategy, model, scenario, merged)
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    out = run_one_run(strategy=strategy, model=model, scenario=scenario, **merged)
    cache_path.write_text(json.dumps(out))
    return out
"""
        )
    )

    cells.append(md("## Fault Coverage"))
    cells.append(
        code(
            """coverage_rows = []
for strategy in STRATEGIES:
    for scenario in ["no_fault", "dp_loss", "tp_loss", "multi_fault"]:
        coverage_rows.append(
            {
                "strategy": DISPLAY[strategy],
                "scenario": scenario,
                "supported": scenario in SUPPORTED[strategy],
            }
        )
coverage_df = pd.DataFrame(coverage_rows)
display(coverage_df.pivot(index="scenario", columns="strategy", values="supported"))
"""
        )
    )

    cells.append(md("## Common Slice: No-Fault Performance"))
    cells.append(
        code(
            """no_fault_rows = []
for model in ["tiny", "mid", "large"]:
    batch = 16 if model == "large" else 32
    for strategy in STRATEGIES:
        out = cached_run(
            strategy=strategy,
            model=model,
            scenario="no_fault",
            batch=batch,
            n_before=6,
            n_after=6,
            n_warmup=2,
        )
        summary = out["summary"]
        no_fault_rows.append(
            {
                "model": model,
                "strategy": DISPLAY[strategy],
                "throughput_steps_per_s": summary.get("throughput_steps_per_s"),
                "peak_mem_mib_max": summary.get("peak_mem_mib_max"),
                "ok": summary.get("ok", False),
            }
        )
no_fault_df = pd.DataFrame(no_fault_rows)
display(no_fault_df)

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
pivot_t = no_fault_df.pivot(index="model", columns="strategy", values="throughput_steps_per_s")
pivot_t = pivot_t[[DISPLAY[s] for s in STRATEGIES]]
pivot_t.plot.bar(ax=axes[0], color=[COLORS[s] for s in STRATEGIES], rot=0)
axes[0].set_title("No-fault throughput")
axes[0].set_ylabel("steps / second")

pivot_m = no_fault_df.pivot(index="model", columns="strategy", values="peak_mem_mib_max")
pivot_m = pivot_m[[DISPLAY[s] for s in STRATEGIES]]
pivot_m.plot.bar(ax=axes[1], color=[COLORS[s] for s in STRATEGIES], rot=0)
axes[1].set_title("Peak GPU memory")
axes[1].set_ylabel("MiB")
plt.tight_layout()
"""
        )
    )

    cells.append(md("## Common Slice: Real DP-Rank Failure"))
    cells.append(
        code(
            """dp_rows = []
for strategy in COMMON_STRATEGIES:
    out = cached_run(
        strategy=strategy,
        model="mid",
        scenario="dp_loss",
        batch=16,
        n_before=12,
        n_after=12,
        n_warmup=3,
        rank_to_drop=min(3, WORLD_SIZE - 1),
    )
    summary = out["summary"]
    dp_rows.append(
        {
            "strategy": DISPLAY[strategy],
            "recovery_ms_median": summary.get("recovery_ms_median"),
            "throughput_steps_per_s": summary.get("throughput_steps_per_s"),
            "active_world_after": summary.get("active_world_after"),
            "ok": summary.get("ok", False),
        }
    )
dp_df = pd.DataFrame(dp_rows)
display(dp_df)

ax = dp_df.plot.bar(
    x="strategy",
    y="recovery_ms_median",
    color=[COLORS[s] for s in COMMON_STRATEGIES],
    rot=0,
    figsize=(8, 4),
    legend=False,
)
ax.set_title("DP-loss recovery latency (mid model)")
ax.set_ylabel("milliseconds")
plt.tight_layout()
"""
        )
    )

    cells.append(md("## Common Slice: Loss Continuity"))
    cells.append(
        code(
            """fig, ax = plt.subplots(figsize=(10, 5))
for strategy in COMMON_STRATEGIES:
    out = cached_run(
        strategy=strategy,
        model="mid",
        scenario="dp_loss",
        batch=16,
        n_before=12,
        n_after=12,
        n_warmup=3,
        rank_to_drop=min(3, WORLD_SIZE - 1),
    )
    curves = []
    for rank_blob in out["per_rank"]:
        if rank_blob.get("dropped") or not rank_blob.get("losses"):
            continue
        curve = pd.DataFrame(rank_blob["losses"], columns=["step", "loss"])
        curve["rank"] = rank_blob["rank"]
        curves.append(curve)
    if not curves:
        continue
    df = pd.concat(curves, ignore_index=True)
    mean_curve = df.groupby("step", as_index=False)["loss"].mean()
    ax.plot(mean_curve["step"], mean_curve["loss"], label=DISPLAY[strategy], color=COLORS[strategy])

kill_step = 3 + 12
ax.axvline(kill_step, color="black", linestyle="--", alpha=0.5)
ax.set_title("Mean survivor loss around DP-rank failure")
ax.set_xlabel("logical step")
ax.set_ylabel("loss")
ax.legend()
plt.tight_layout()
"""
        )
    )

    cells.append(md("## Common Slice: GPU Utilization Around DP Failure"))
    cells.append(
        code(
            """fig, ax = plt.subplots(figsize=(10, 5))
for strategy in COMMON_STRATEGIES:
    out = cached_run(
        strategy=strategy,
        model="mid",
        scenario="dp_loss",
        batch=16,
        n_before=12,
        n_after=12,
        n_warmup=3,
        rank_to_drop=min(3, WORLD_SIZE - 1),
        sample_util=True,
    )
    util_rank0 = next((row for row in out["per_rank"] if row.get("util_samples")), None)
    if util_rank0 is None:
        continue
    points = []
    for sample in util_rank0["util_samples"]:
        gpu0 = next((row for row in sample["rows"] if row["gpu"] == 0), None)
        if gpu0:
            points.append((sample["t_s"], gpu0["util_pct"]))
    if not points:
        continue
    t_s, util = zip(*points)
    ax.plot(t_s, util, label=DISPLAY[strategy], color=COLORS[strategy])

ax.set_title("GPU 0 utilization timeline")
ax.set_xlabel("time (s)")
ax.set_ylabel("utilization (%)")
ax.legend()
plt.tight_layout()
"""
        )
    )

    cells.append(md("## fluidft-Only: TP Loss and Multi-Fault"))
    cells.append(
        code(
            """fluidft_rows = []
for scenario in ["tp_loss", "multi_fault"]:
    out = cached_run(
        strategy="fluidft_planned",
        model="mid",
        scenario=scenario,
        batch=16,
        n_before=10,
        n_after=10,
        n_warmup=3,
        rank_to_drop=min(3, WORLD_SIZE - 1),
        second_rank_to_drop=min(5, WORLD_SIZE - 1),
    )
    summary = out["summary"]
    fluidft_rows.append(
        {
            "scenario": scenario,
            "recovery_ms_median": summary.get("recovery_ms_median"),
            "second_recovery_ms_median": summary.get("second_recovery_ms_median"),
            "active_world_after": summary.get("active_world_after"),
            "ok": summary.get("ok", False),
        }
    )
fluidft_df = pd.DataFrame(fluidft_rows)
display(fluidft_df)
"""
        )
    )

    cells.append(md("## Summary Table"))
    cells.append(
        code(
            """summary_rows = []
for strategy in STRATEGIES:
    for scenario in ["no_fault", "dp_loss", "tp_loss", "multi_fault"]:
        if scenario not in SUPPORTED[strategy]:
            summary_rows.append(
                {
                    "strategy": DISPLAY[strategy],
                    "scenario": scenario,
                    "status": "unsupported",
                    "throughput_steps_per_s": np.nan,
                    "recovery_ms_median": np.nan,
                    "active_world_after": np.nan,
                }
            )
            continue
        model = "large" if scenario == "no_fault" else "mid"
        batch = 16 if model != "tiny" else 32
        out = cached_run(
            strategy=strategy,
            model=model,
            scenario=scenario,
            batch=batch,
            n_before=10,
            n_after=10,
            n_warmup=3,
            rank_to_drop=min(3, WORLD_SIZE - 1),
            second_rank_to_drop=min(5, WORLD_SIZE - 1),
        )
        summary = out["summary"]
        summary_rows.append(
            {
                "strategy": DISPLAY[strategy],
                "scenario": scenario,
                "status": "ok" if summary.get("ok") else "error",
                "throughput_steps_per_s": summary.get("throughput_steps_per_s"),
                "recovery_ms_median": summary.get("recovery_ms_median"),
                "active_world_after": summary.get("active_world_after"),
            }
        )
summary_df = pd.DataFrame(summary_rows)
display(summary_df)
"""
        )
    )

    cells.append(
        md(
            """## Reading Guide

- Use the **no-fault** section to compare raw steady-state cost.
- Use the **DP-loss** section for the apples-to-apples real-library comparison.
- Treat **TP loss** and **multi-fault** as fluidft-specific capability demonstrations, not direct TorchFT/NVRx comparisons.
"""
        )
    )

    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb["metadata"]["language_info"] = {"name": "python", "version": "3.12"}

    out_path = Path("examples/comparison_notebook.ipynb")
    out_path.write_text(nbf.writes(nb))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
