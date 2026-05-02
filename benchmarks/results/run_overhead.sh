#!/usr/bin/env bash
set -euo pipefail
ROOT="${ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "${ROOT}"

OUT_DIR="runs/results/overhead/$(date +%Y%m%d_%H%M%S)"
mkdir -p "${OUT_DIR}"

export TOKENIZERS_PARALLELISM=false FLUIDFT_DCP_NO_DIST=1
export DP_SIZE="${DP_SIZE:-2}" TP_SIZE="${TP_SIZE:-4}"

# Two trials each to compute mean across runs.
for trial in 1 2 3; do
  for mode in plain fluidft; do
    echo "=== trial $trial mode $mode ==="
    python3 -m torch.distributed.run --standalone --nproc-per-node 8 \
      benchmarks/results/run_overhead.py \
        --mode "$mode" --steps 24 --warmup 4 \
        --out "${OUT_DIR}/trial${trial}_${mode}.json" \
      2>&1 | tail -3
  done
done
ls "${OUT_DIR}"
