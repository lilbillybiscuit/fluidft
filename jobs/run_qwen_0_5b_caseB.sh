#!/usr/bin/env bash
# liverecovery.md Case B: DP=4 × TP=2 on 8 GPUs, no spare.
# Qwen 0.5B has 14 attention heads — only TP ∈ {1,2,7,14} divide cleanly,
# so the canonical TP=4 demo uses Qwen 1.5B. With Qwen 0.5B the demo is:
# kill rank 5 (in R2 = ranks 4,5). R2 collapses from TP=2 to TP=1.
# Retained capacity = (2+2+2+1)/(2+2+2+2) = 7/8 = 87.5% (vs 75% for drop).

set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "${ROOT}"

PY="${PY:-python3}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-0.5B-Instruct}"
OUT_DIR="${OUT_DIR:-runs/case_b/$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${OUT_DIR}"

export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE=1
export NCCL_SHM_DISABLE=1
export TOKENIZERS_PARALLELISM=false
export FLUIDFT_DCP_NO_DIST=1
export FLUIDFT_LIVE_RESHARD=1
export FLUIDFT_RECOVERY_TRANSPORT=c10d
export MODEL_NAME

MASTER_ADDR="127.0.0.1"
MASTER_PORT=$((30000 + RANDOM % 10000))
COORD_PORT=$((40000 + RANDOM % 10000))
export MASTER_ADDR MASTER_PORT
export FLUID_COORDINATOR_URL="http://127.0.0.1:${COORD_PORT}"
export FLUID_JOB_ID="qwen-0-5b-caseB-$$"

echo "[caseB] starting coordinator on ${COORD_PORT}"
${PY} -m fluidft.runtime.coordinator \
  --host 0.0.0.0 --port "${COORD_PORT}" \
  --store "${OUT_DIR}/control_store.json" \
  >"${OUT_DIR}/coordinator.log" 2>&1 &
coord_pid=$!
trap "kill ${coord_pid} 2>/dev/null || true; kill ${injector_pid:-0} 2>/dev/null || true" EXIT

# wait for coordinator
for _ in $(seq 1 30); do
  if curl -fsS "${FLUID_COORDINATOR_URL}/v1/jobs/bootstrap/state" >/dev/null 2>&1; then break; fi
  sleep 0.5
done

echo "[caseB] starting external SIGKILL injector for rank 5 after step 4"
${PY} scripts/external_failure_injector.py \
  --coordinator "${FLUID_COORDINATOR_URL}" \
  --job-id "${FLUID_JOB_ID}" \
  --rank 5 --after-step 4 --delay-s 2 \
  --log "${OUT_DIR}/external_injector.jsonl" >"${OUT_DIR}/injector.log" 2>&1 &
injector_pid=$!

echo "[caseB] launching 8-GPU torchrun"
${PY} -m torch.distributed.run \
  --standalone --nproc-per-node 8 \
  examples/qwen_1_5b/train.py \
    --model "${MODEL_NAME}" \
    --policy examples/qwen_1_5b/policy.yaml \
    --output-dir "${OUT_DIR}" \
    --tp-size 2 --dp-groups 4 \
    --steps 12 --batch-size 1 --max-len 256 \
    --checkpoint-every 4 --skip-final-checkpoint \
    --save-final-model \
  2>&1 | tee "${OUT_DIR}/train.log"

echo "[caseB] done; summary at ${OUT_DIR}/summary.json"
