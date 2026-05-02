"""Sweep recovery latency across model sizes.

For each (num_layers, H, W) configuration:
  1. Spawn the live-recovery demo as a subprocess.
  2. The demo measures peer-broadcast reshard time and ckpt-roundtrip time
     for the full AdamW state (param + exp_avg + exp_avg_sq).
  3. Append the resulting JSON record to ``--out``.

The configs are chosen to span ~100 MB to ~50 GB of total Adam state, in
two slices:
  (A) "wide" slice: fixed depth, varying hidden dim
  (B) "deep" slice: fixed hidden dim, varying depth
so the resulting plots can show whether per-tensor count or per-tensor
size dominates each path's latency.

Usage:
    /home/bq/projects/csproj/fluidft/vendor/pytorch/.venv/bin/python \\
        tests/fluidft_seam/sweep_recovery_perf.py \\
        --out tests/fluidft_seam/results/sweep.jsonl
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEMO = Path(__file__).parent / "demo_live_recovery.py"
PYTHON = "/home/bq/projects/csproj/fluidft/vendor/pytorch/.venv/bin/python"

# (tag, num_layers, H, W)
CONFIGS = [
    # depth sweep at fixed hidden=2048 — varies tensor count
    ("depth-4",      4,  2048, 2048),   # ~0.2 GB Adam state
    ("depth-8",      8,  2048, 2048),   # ~0.4 GB
    ("depth-16",    16,  2048, 2048),   # ~0.8 GB
    ("depth-32",    32,  2048, 2048),   # ~1.6 GB
    ("depth-64",    64,  2048, 2048),   # ~3.2 GB
    # width sweep at fixed depth=16 — varies tensor size
    ("width-1024",  16,  1024, 1024),   # ~0.2 GB
    ("width-2048",  16,  2048, 2048),   # ~0.8 GB (== depth-16)
    ("width-4096",  16,  4096, 4096),   # ~3.1 GB
    ("width-8192",  16,  8192, 8192),   # ~12.6 GB
    # large model: deep + wide — closer to a realistic ~7B model footprint
    ("large-32x4096",  32,  4096, 4096),  # ~6.3 GB
    ("xlarge-64x4096", 64,  4096, 4096),  # ~12.6 GB
    ("xxlarge-32x8192", 32, 8192, 8192),  # ~25 GB
    # Qwen 7B anchor configs — shapes matched to Qwen2.5-7B-Instruct's
    # per-layer projections (28 layers, hidden=3584, intermediate=18944,
    # GQA num_kv_heads=4 → kv_dim=512). Each config exercises one
    # projection-type's geometry across all 28 layers.
    ("qwen7b-attn-qo", 28, 3584, 3584),     # q/o projections, ~4.3 GB
    ("qwen7b-attn-kv", 28, 3584,  512),     # k/v projections (GQA), ~0.6 GB
    ("qwen7b-mlp",     28, 3584, 18944),    # gate/up/down, ~22.8 GB
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output JSONL file")
    ap.add_argument("--filter", default="",
                    help="Only run configs whose tag contains this substring")
    ap.add_argument("--steps-before", type=int, default=3)
    ap.add_argument("--steps-after", type=int, default=3)
    ap.add_argument("--mode", choices=["per-tensor", "batched", "both"],
                    default="both",
                    help="reshard mode(s) to benchmark")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        backup = out.with_suffix(out.suffix + f".bak.{int(time.time())}")
        shutil.move(out, backup)
        print(f"backed up existing results to {backup.name}")

    configs = [c for c in CONFIGS if args.filter in c[0]]
    modes = ["per-tensor", "batched"] if args.mode == "both" else [args.mode]
    total = len(configs) * len(modes)
    print(f"running {len(configs)} configs x {len(modes)} modes "
          f"= {total} runs (filter={args.filter!r}, modes={modes})")
    print(f"writing to {out}\n")

    run_idx = 0
    for tag, n, h, w in configs:
        size_gb = n * h * w * 3 * 4 / 1e9
        for mode in modes:
            run_idx += 1
            tag_full = f"{tag}::{mode}"
            print(f"[{run_idx}/{total}] {tag_full:35s} layers={n:3d} "
                  f"H={h:5d} W={w:5d}  ({size_gb:.2f} GB Adam)... ",
                  end="", flush=True)
            env = {
                **os.environ,
                "FLUIDFT_NUM_LAYERS": str(n),
                "FLUIDFT_H": str(h),
                "FLUIDFT_W": str(w),
                "FLUIDFT_TAG": tag_full,
                "FLUIDFT_RESULTS": str(out),
                "FLUIDFT_STEPS_BEFORE": str(args.steps_before),
                "FLUIDFT_STEPS_AFTER": str(args.steps_after),
                "FLUIDFT_QUIET": "1",
                "FLUIDFT_BATCHED": "1" if mode == "batched" else "0",
                "OMP_NUM_THREADS": "1",
            }
            t0 = time.perf_counter()
            timeout_s = max(120, int(size_gb * 30))
            try:
                r = subprocess.run(
                    [PYTHON, str(DEMO)],
                    env=env, timeout=timeout_s,
                    capture_output=True, text=True,
                )
                wall = time.perf_counter() - t0
                if r.returncode != 0:
                    print(f"FAIL ({wall:.1f}s, rc={r.returncode})")
                    tail = "\n    ".join(r.stderr.strip().splitlines()[-5:])
                    print(f"    stderr tail: {tail}")
                else:
                    print(f"ok ({wall:.1f}s)")
            except subprocess.TimeoutExpired:
                wall = time.perf_counter() - t0
                print(f"TIMEOUT after {wall:.1f}s")

    print(f"\ndone. raw results in {out}")
    n_records = sum(1 for _ in out.open()) if out.exists() else 0
    print(f"  {n_records} JSON records written")


if __name__ == "__main__":
    main()
