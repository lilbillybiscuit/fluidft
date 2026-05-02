"""Sweep DP=2 recovery cases.

Runs ``demo_dp_recovery.py`` for increasing model sizes and both recovery
paths:

  * dp-peer: true hard-failure path, donor is the matching DP replica shard.
  * generic-batched: generic cross-mesh bridge path for comparison.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time
from pathlib import Path


DEMO = Path(__file__).parent / "demo_dp_recovery.py"
PYTHON = "/home/bq/projects/csproj/fluidft/vendor/pytorch/.venv/bin/python"

# (tag, num_layers, H, W). W must be divisible by TP=3.
CONFIGS = [
    ("small-4x2048x1536", 4, 2048, 1536),      # 0.15 GB total, 0.03 GB spare
    ("depth-16x2048x1536", 16, 2048, 1536),   # 0.60 GB total, 0.10 GB spare
    ("depth-64x2048x1536", 64, 2048, 1536),   # 2.42 GB total, 0.40 GB spare
    ("width-16x4096x3072", 16, 4096, 3072),   # 2.42 GB total, 0.40 GB spare
    ("large-16x8192x6144", 16, 8192, 6144),   # 9.66 GB total, 1.61 GB spare
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--mode",
        choices=["dp-peer", "generic-batched", "both"],
        default="both",
    )
    parser.add_argument("--filter", default="")
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        backup = out.with_suffix(out.suffix + f".bak.{int(time.time())}")
        shutil.move(out, backup)
        print(f"backed up existing results to {backup.name}")

    configs = [cfg for cfg in CONFIGS if args.filter in cfg[0]]
    modes = ["dp-peer", "generic-batched"] if args.mode == "both" else [args.mode]
    total = len(configs) * len(modes)
    print(f"running {len(configs)} configs x {len(modes)} modes = {total} runs")
    print(f"writing to {out}\n")

    idx = 0
    for tag, layers, h, w in configs:
        total_gb = layers * h * w * 3 * 4 / 1e9
        spare_gb = total_gb / 6
        for mode in modes:
            idx += 1
            full_tag = f"{tag}::{mode}"
            print(
                f"[{idx}/{total}] {full_tag:38s} total={total_gb:.2f} GB "
                f"spare={spare_gb:.2f} GB... ",
                end="",
                flush=True,
            )
            env = {
                **os.environ,
                "FLUIDFT_DP_MODE": mode,
                "FLUIDFT_TAG": full_tag,
                "FLUIDFT_NUM_LAYERS": str(layers),
                "FLUIDFT_H": str(h),
                "FLUIDFT_W": str(w),
                "FLUIDFT_RESULTS": str(out),
                "FLUIDFT_QUIET": "1",
                "OMP_NUM_THREADS": "1",
            }
            timeout_s = max(180, int(total_gb * 45))
            start = time.perf_counter()
            try:
                result = subprocess.run(
                    [PYTHON, str(DEMO)],
                    env=env,
                    timeout=timeout_s,
                    capture_output=True,
                    text=True,
                )
            except subprocess.TimeoutExpired:
                print(f"TIMEOUT after {time.perf_counter() - start:.1f}s")
                continue
            wall = time.perf_counter() - start
            if result.returncode == 0:
                print(f"ok ({wall:.1f}s)")
            else:
                print(f"FAIL rc={result.returncode} ({wall:.1f}s)")
                lines = result.stderr.strip().splitlines()
                if lines:
                    print("\n".join("    " + line for line in lines[-8:]))

    n_records = sum(1 for _ in out.open()) if out.exists() else 0
    print(f"\ndone. {n_records} JSON records written to {out}")


if __name__ == "__main__":
    main()
