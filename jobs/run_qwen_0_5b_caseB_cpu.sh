#!/usr/bin/env bash
# liverecovery.md Case B on CPU with core pinning.
#
# Layout:
#   - 32 total vCPUs.
#   - Cores 0-7  (8 vCPUs) reserved for management: coordinator, injector,
#     plus shell/IO. The launcher itself runs pinned to 0-7.
#   - Cores 8-31 (24 vCPUs) split across 8 training ranks: 3 cores each.
#       rank 0 -> cores 8-10
#       rank 1 -> cores 11-13
#       rank 2 -> cores 14-16
#       rank 3 -> cores 17-19
#       rank 4 -> cores 20-22
#       rank 5 -> cores 23-25
#       rank 6 -> cores 26-28
#       rank 7 -> cores 29-31
#
# DP=4 × TP=2 = 8 ranks. Kill rank 5 after step 4. R2 (ranks 4,5) collapses
# from TP=2 to TP=1. Demonstrates Case B recovery on CPU with `gloo`.

set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "${ROOT}"

PY="${PY:-python3}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-0.5B-Instruct}"
OUT_DIR="${OUT_DIR:-runs/case_b_cpu/$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${OUT_DIR}"

export TOKENIZERS_PARALLELISM=false
export FLUIDFT_DCP_NO_DIST=1
export FLUIDFT_LIVE_RESHARD=1
export FLUIDFT_RECOVERY_TRANSPORT=c10d
export FLUID_DISABLE_CUDA=1
export MODEL_NAME

# CPU-only: gloo backend, no NCCL. Cap intra-op threads so 3 cores ≈ 3 threads.
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export GLOO_SOCKET_IFNAME=lo

MASTER_ADDR="127.0.0.1"
MASTER_PORT=$((30000 + RANDOM % 10000))
COORD_PORT=$((40000 + RANDOM % 10000))
export MASTER_ADDR MASTER_PORT
export FLUID_COORDINATOR_URL="http://127.0.0.1:${COORD_PORT}"
export FLUID_JOB_ID="qwen-0-5b-caseB-cpu-$$"

# Pin the management work (this script + the coordinator) to cores 0-7.
echo "[caseB-cpu] starting coordinator on ${COORD_PORT} pinned to cores 0-7"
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

echo "[caseB-cpu] starting external SIGKILL injector for rank 5 after step 4"
taskset -c 0-7 ${PY} scripts/external_failure_injector.py \
  --coordinator "${FLUID_COORDINATOR_URL}" \
  --job-id "${FLUID_JOB_ID}" \
  --rank 5 --after-step 4 --delay-s 2 \
  --log "${OUT_DIR}/external_injector.jsonl" >"${OUT_DIR}/injector.log" 2>&1 &
injector_pid=$!

# Launch each training rank pinned to its own 3-core slice (cores 8-31).
# We spawn ranks individually rather than via torchrun so taskset can scope
# affinity per process.
RANKS=8
RANK_CORES=(8-10 11-13 14-16 17-19 20-22 23-25 26-28 29-31)

pids=()
echo "[caseB-cpu] launching ${RANKS} ranks pinned to cores 8-31 (3 each)"
for r in $(seq 0 $((RANKS - 1))); do
  cores="${RANK_CORES[$r]}"
  RANK="${r}" LOCAL_RANK="${r}" WORLD_SIZE="${RANKS}" \
  MASTER_ADDR="${MASTER_ADDR}" MASTER_PORT="${MASTER_PORT}" \
  taskset -c "${cores}" \
    ${PY} examples/qwen_1_5b/train.py \
      --model "${MODEL_NAME}" \
      --policy examples/qwen_1_5b/policy.yaml \
      --output-dir "${OUT_DIR}" \
      --tp-size 2 --dp-groups 4 \
      --steps 8 --batch-size 1 --max-len 64 \
      --checkpoint-every 0 --skip-final-checkpoint --no-save-final-model \
      --device cpu \
      --data-parquet /workspace/csproj/rltest/data/gsm8k/train.parquet \
      >"${OUT_DIR}/rank_${r}.log" 2>&1 &
  pids+=($!)
done

echo "[caseB-cpu] ranks launched: ${pids[*]}"
wait || true
echo "[caseB-cpu] done; summary at ${OUT_DIR}/summary.json"
