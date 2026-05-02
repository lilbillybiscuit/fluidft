#!/usr/bin/env bash
# liverecovery.md Case A: DP=3 × TP=2 + 2 dormant spares on 8 GPUs.
# Qwen 0.5B has 14 heads — only TP ∈ {1,2,7,14} are valid. We keep TP=2.
# Kill rank 5 (R2.T1). Spare 6 takes over via COPY_SHARD_FROM_PEER from a
# healthy peer's TP idx 1. TP degree of R2 stays at 2.

set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "${ROOT}"

PY="${PY:-python3}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-0.5B-Instruct}"
OUT_DIR="${OUT_DIR:-runs/case_a/$(date +%Y%m%d_%H%M%S)}"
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
export FLUID_JOB_ID="qwen-0-5b-caseA-$$"
export FLUID_SPARE_RANKS="6,7"

echo "[caseA] starting coordinator on ${COORD_PORT}"
${PY} -m fluidft.runtime.coordinator \
  --host 0.0.0.0 --port "${COORD_PORT}" \
  --store "${OUT_DIR}/control_store.json" \
  >"${OUT_DIR}/coordinator.log" 2>&1 &
coord_pid=$!
trap "kill ${coord_pid} 2>/dev/null || true; kill ${injector_pid:-0} 2>/dev/null || true" EXIT

for _ in $(seq 1 30); do
  if curl -fsS "${FLUID_COORDINATOR_URL}/v1/jobs/bootstrap/state" >/dev/null 2>&1; then break; fi
  sleep 0.5
done

echo "[caseA] starting external SIGKILL injector for rank 5 after step 4"
${PY} scripts/external_failure_injector.py \
  --coordinator "${FLUID_COORDINATOR_URL}" \
  --job-id "${FLUID_JOB_ID}" \
  --rank 5 --after-step 4 --delay-s 2 \
  --log "${OUT_DIR}/external_injector.jsonl" >"${OUT_DIR}/injector.log" 2>&1 &
injector_pid=$!

echo "[caseA] launching 8-GPU torchrun (6 active + 2 spare)"
${PY} -m torch.distributed.run \
  --standalone --nproc-per-node 8 \
  examples/qwen_1_5b/train.py \
    --model "${MODEL_NAME}" \
    --policy examples/qwen_1_5b/policy.yaml \
    --output-dir "${OUT_DIR}" \
    --tp-size 2 --dp-groups 3 \
    --spare-ranks "6,7" \
    --steps 12 --batch-size 1 --max-len 256 \
    --checkpoint-every 4 --skip-final-checkpoint \
    --save-final-model \
  2>&1 | tee "${OUT_DIR}/train.log"

echo "[caseA] done; summary at ${OUT_DIR}/summary.json"
