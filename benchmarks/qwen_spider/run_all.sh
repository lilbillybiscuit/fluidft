#!/usr/bin/env bash
# Run every fault scenario in benchmarks/qwen_spider/train.py back-to-back
# and collect the per-step JSONL into a single results table.

set -uo pipefail
cd "$(dirname "$0")/../.."   # repo root = fluidft/

PY=/home/bq/projects/csproj/fluidft/vendor/pytorch/.venv/bin/python
export PYTHONPATH=.

OUT_DIR=benchmarks/qwen_spider/results
mkdir -p "$OUT_DIR"

MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
TP=${TP:-2}
DP=${DP:-4}
PP=${PP:-1}
STEPS=${STEPS:-8}
FAULT_STEP=${FAULT_STEP:-4}
MAX_LEN=${MAX_LEN:-256}

SCENARIOS=("none" "drop_dp_rank" "shrink_tp" "swap_spare" "reshard" "ckpt")

for sc in "${SCENARIOS[@]}"; do
  out=$OUT_DIR/${sc}.jsonl
  echo "=== running scenario: $sc -> $out ==="
  $PY -m torch.distributed.run --standalone --nproc-per-node 8 \
    benchmarks/qwen_spider/train.py \
    --tp "$TP" --dp "$DP" --pp "$PP" \
    --steps "$STEPS" --fault "$sc" --fault-step "$FAULT_STEP" \
    --max-len "$MAX_LEN" --model "$MODEL" \
    --out "$out" \
    2>&1 | grep -E "^\[r0\]|^\[r1\] plan|^\[r2\] plan|^\[r3\] plan|FAULT|fault" \
    | tee -a "$OUT_DIR/${sc}.log" | tail -20
  echo
done

echo "=== summary ==="
$PY benchmarks/qwen_spider/summarize.py "$OUT_DIR"
