"""Run 8 hard-failure DP-peer recovery arrangements."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time
from pathlib import Path


PYTHON = "/home/bq/projects/csproj/fluidft/vendor/pytorch/.venv/bin/python"
DEMO = Path(__file__).parent / "demo_arrangement_recovery.py"

# 8 real arrangements that fit on 8 GPUs with at least one hot spare.
# Format: (tag, DP, PP, TP)
COMBOS = [
    ("dp2-pp1-tp1", 2, 1, 1),
    ("dp2-pp1-tp2", 2, 1, 2),
    ("dp2-pp1-tp3", 2, 1, 3),
    ("dp3-pp1-tp1", 3, 1, 1),
    ("dp3-pp1-tp2", 3, 1, 2),
    ("dp4-pp1-tp1", 4, 1, 1),
    ("dp2-pp2-tp1", 2, 2, 1),
    ("dp2-pp3-tp1", 2, 3, 1),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--filter", default="")
    parser.add_argument("--layers", type=int, default=16)
    parser.add_argument("--H", type=int, default=4096)
    parser.add_argument("--W", type=int, default=3072)
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        backup = out.with_suffix(out.suffix + f".bak.{int(time.time())}")
        shutil.move(out, backup)
        print(f"backed up existing results to {backup.name}")

    combos = [combo for combo in COMBOS if args.filter in combo[0]]
    print(f"running {len(combos)} DP/PP/TP arrangements")
    print(f"model per PP-stage: layers={args.layers}, H={args.H}, W={args.W}")
    print(f"writing to {out}\n")

    for idx, (tag, dp, pp, tp) in enumerate(combos, 1):
        stage_gb = args.layers * args.H * args.W * 3 * 4 / 1e9
        total_gb = stage_gb * pp
        recovered_gb = stage_gb / tp
        print(
            f"[{idx}/{len(combos)}] {tag:14s} total={total_gb:.2f} GB "
            f"recovered={recovered_gb:.2f} GB... ",
            end="",
            flush=True,
        )
        env = {
            **os.environ,
            "FLUIDFT_DP": str(dp),
            "FLUIDFT_PP": str(pp),
            "FLUIDFT_TP": str(tp),
            "FLUIDFT_NUM_LAYERS": str(args.layers),
            "FLUIDFT_H": str(args.H),
            "FLUIDFT_W": str(args.W),
            "FLUIDFT_TAG": tag,
            "FLUIDFT_RESULTS": str(out),
            "FLUIDFT_QUIET": "1",
            "OMP_NUM_THREADS": "1",
        }
        start = time.perf_counter()
        result = subprocess.run(
            [PYTHON, str(DEMO)],
            env=env,
            timeout=max(180, int(total_gb * 45)),
            capture_output=True,
            text=True,
        )
        elapsed = time.perf_counter() - start
        if result.returncode == 0:
            print(f"ok ({elapsed:.1f}s)")
        else:
            print(f"FAIL rc={result.returncode} ({elapsed:.1f}s)")
            lines = (result.stderr or result.stdout).strip().splitlines()
            for line in lines[-10:]:
                print(f"    {line}")

    n = sum(1 for _ in out.open()) if out.exists() else 0
    print(f"\ndone. {n} JSON records written to {out}")


if __name__ == "__main__":
    main()
