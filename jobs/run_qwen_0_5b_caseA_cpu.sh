#!/usr/bin/env bash
# liverecovery.md Case A on CPU with core pinning.
#
# Layout: 32 vCPUs, 8 reserved for management (cores 0-7), 24 for ranks
# (3 cores each, cores 8-31). DP=3 × TP=2 + 2 dormant spares = 8 ranks.
# Kill rank 5 (R2.T1). Spare 6 takes over via COPY_SHARD_FROM_PEER.

set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "${ROOT}"

PY="${PY:-python3}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-0.5B-Instruct}"
OUT_DIR="${OUT_DIR:-runs/case_a_cpu/$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${OUT_DIR}"

export TOKENIZERS_PARALLELISM=false
export FLUIDFT_DCP_NO_DIST=1
export FLUIDFT_LIVE_RESHARD=1
export FLUIDFT_RECOVERY_TRANSPORT=c10d
export FLUID_DISABLE_CUDA=1
export MODEL_NAME
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export GLOO_SOCKET_IFNAME=lo

MASTER_ADDR="127.0.0.1"
MASTER_PORT=$((30000 + RANDOM % 10000))
COORD_PORT=$((40000 + RANDOM % 10000))
export MASTER_ADDR MASTER_PORT
export FLUID_COORDINATOR_URL="http://127.0.0.1:${COORD_PORT}"
export FLUID_JOB_ID="qwen-0-5b-caseA-cpu-$$"
export FLUID_SPARE_RANKS="6,7"

echo "[caseA-cpu] starting coordinator on ${COORD_PORT} pinned to cores 0-7"
taskset -c 0-7 ${PY} -m fluidft.runtime.coordinator \
  --host 0.0.0.0 --port "${COORD_PORT}" \
  --store "${OUT_DIR}/control_store.json" \
  >"${OUT_DIR}/coordinator.log" 2>&1 &
coord_pid=$!
trap "kill ${coord_pid} 2>/dev/null || true; kill ${injector_pid:-0} 2>/dev/null || true" EXIT

for _ in $(seq 1 30); do
  if curl -fsS "${FLUID_COORDINATOR_URL}/v1/jobs/bootstrap/state" >/dev/null 2>&1; then break; fi
  sleep 0.5
done

echo "[caseA-cpu] starting external SIGKILL injector for rank 5 after step 4"
taskset -c 0-7 ${PY} scripts/external_failure_injector.py \
  --coordinator "${FLUID_COORDINATOR_URL}" \
  --job-id "${FLUID_JOB_ID}" \
  --rank 5 --after-step 4 --delay-s 2 \
  --log "${OUT_DIR}/external_injector.jsonl" >"${OUT_DIR}/injector.log" 2>&1 &
injector_pid=$!

RANKS=8
RANK_CORES=(8-10 11-13 14-16 17-19 20-22 23-25 26-28 29-31)

pids=()
echo "[caseA-cpu] launching ${RANKS} ranks (6 active + 2 spare) pinned to cores 8-31"
for r in $(seq 0 $((RANKS - 1))); do
  cores="${RANK_CORES[$r]}"
  RANK="${r}" LOCAL_RANK="${r}" WORLD_SIZE="${RANKS}" \
  MASTER_ADDR="${MASTER_ADDR}" MASTER_PORT="${MASTER_PORT}" \
  taskset -c "${cores}" \
    ${PY} examples/qwen_1_5b/train.py \
      --model "${MODEL_NAME}" \
      --policy examples/qwen_1_5b/policy.yaml \
      --output-dir "${OUT_DIR}" \
      --tp-size 2 --dp-groups 3 \
      --spare-ranks "6,7" \
      --steps 8 --batch-size 1 --max-len 64 \
      --checkpoint-every 0 --skip-final-checkpoint --no-save-final-model \
      --device cpu \
      --data-parquet /workspace/csproj/rltest/data/gsm8k/train.parquet \
      >"${OUT_DIR}/rank_${r}.log" 2>&1 &
  pids+=($!)
done

echo "[caseA-cpu] ranks launched: ${pids[*]}"
wait || true
echo "[caseA-cpu] done; summary at ${OUT_DIR}/summary.json"
