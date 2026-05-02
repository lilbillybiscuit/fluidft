#!/usr/bin/env bash
#SBATCH --job-name=qwen15-fluidft
#SBATCH --partition=scavenge_gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem-per-cpu=12G
#SBATCH --time=01:00:00
#SBATCH --constraint="a5000|rtx3090|a100"
#SBATCH --output=jobs/logs/qwen_1_5b_fluidft_%j.out
#SBATCH --error=jobs/logs/qwen_1_5b_fluidft_%j.err

set -euo pipefail

SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
if [[ -f "${SUBMIT_DIR}/pyproject.toml" && -d "${SUBMIT_DIR}/fluidft" ]]; then
  DEFAULT_FLUIDFT_REPO="${SUBMIT_DIR}"
elif [[ -f "${SUBMIT_DIR}/fluidft/pyproject.toml" ]]; then
  DEFAULT_FLUIDFT_REPO="${SUBMIT_DIR}/fluidft"
else
  DEFAULT_FLUIDFT_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
ROOT="${ROOT:-$(cd "${DEFAULT_FLUIDFT_REPO}/.." && pwd)}"
FLUIDFT_REPO="${FLUIDFT_REPO:-${DEFAULT_FLUIDFT_REPO}}"
FLUIDFT_VENV="${FLUIDFT_VENV:-${ROOT}/.venv}"

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-1.5B-Instruct}"
STEPS="${STEPS:-8}"
BATCH_SIZE="${BATCH_SIZE:-1}"
MAX_LEN="${MAX_LEN:-256}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
LR="${LR:-2e-5}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-4}"
CHECKPOINT_TIMEOUT="${CHECKPOINT_TIMEOUT:-600}"
POST_HEARTBEAT_SLEEP="${POST_HEARTBEAT_SLEEP:-0}"
SKIP_FINAL_CHECKPOINT="${SKIP_FINAL_CHECKPOINT:-0}"
SAVE_FINAL_MODEL="${SAVE_FINAL_MODEL:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
MAX_RESTARTS="${MAX_RESTARTS:-1}"
DP_GROUPS="${DP_GROUPS:-2}"
TP_SIZE="${TP_SIZE:-1}"
PP_SIZE="${PP_SIZE:-1}"
CP_SIZE="${CP_SIZE:-1}"
EP_SIZE="${EP_SIZE:-1}"
FLUIDFT_LIVE_RESHARD="${FLUIDFT_LIVE_RESHARD:-1}"
FLUIDFT_RECOVERY_TRANSPORT="${FLUIDFT_RECOVERY_TRANSPORT:-auto}"
FLUIDFT_MIN_DP="${FLUIDFT_MIN_DP:-2}"
DATA_PARQUET="${DATA_PARQUET:-${ROOT}/rltest/data/gsm8k/train.parquet}"
SYNTHETIC_DATA="${SYNTHETIC_DATA:-0}"
FLUIDFT_DCP_NO_DIST="${FLUIDFT_DCP_NO_DIST:-1}"
FAULT_ENABLED="${FAULT_ENABLED:-0}"
FAULT_RANK="${FAULT_RANK:-1}"
FAULT_AFTER_STEP="${FAULT_AFTER_STEP:-1}"
FAULT_DELAY_S="${FAULT_DELAY_S:-0}"

cd "${FLUIDFT_REPO}"
mkdir -p jobs/logs

if [[ -f "${FLUIDFT_VENV}/bin/activate" ]]; then
  source "${FLUIDFT_VENV}/bin/activate"
fi
if [[ -x "${FLUIDFT_VENV}/bin/python" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-${FLUIDFT_VENV}/bin/python}"
else
  PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
fi

RUN_DIR="${RUN_DIR:-runs/qwen_1_5b/${SLURM_JOB_ID}}"
mkdir -p "${RUN_DIR}"

export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"
export NCCL_NET_GDR_LEVEL="${NCCL_NET_GDR_LEVEL:-0}"
export NCCL_SOCKET_FAMILY="${NCCL_SOCKET_FAMILY:-AF_INET}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-^lo,^docker,^usb,^br,^virbr,^tap,^vir}"
export TORCH_NCCL_ENABLE_MONITORING="${TORCH_NCCL_ENABLE_MONITORING:-0}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export MODEL_NAME STEPS BATCH_SIZE MAX_LEN GRAD_ACCUM LR CHECKPOINT_EVERY CHECKPOINT_TIMEOUT RUN_DIR DATA_PARQUET MAX_RESTARTS
export POST_HEARTBEAT_SLEEP
export SKIP_FINAL_CHECKPOINT SAVE_FINAL_MODEL
export FLUIDFT_LIVE_RESHARD FLUIDFT_RECOVERY_TRANSPORT FLUIDFT_MIN_DP
export DP_GROUPS TP_SIZE PP_SIZE CP_SIZE EP_SIZE
export FLUIDFT_DCP_NO_DIST
export FLUID_JOB_ID="${FLUID_JOB_ID:-qwen-1-5b-${SLURM_JOB_ID}}"

master_addr="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
coord_port="${COORD_PORT:-$((49000 + SLURM_JOB_ID % 10000))}"
master_port="${MASTER_PORT:-$((50000 + SLURM_JOB_ID % 10000))}"
export MASTER_ADDR="${MASTER_ADDR:-${master_addr}}"
export MASTER_PORT="${master_port}"
export FLUID_COORDINATOR_URL="http://${master_addr}:${coord_port}"

"${PYTHON_BIN}" - <<'PY' >"${RUN_DIR}/env.json"
import json
import os

print(json.dumps(dict(sorted(os.environ.items())), indent=2, sort_keys=True))
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  {
    nvidia-smi -L
    echo
    nvidia-smi
  } >"${RUN_DIR}/nvidia-smi.txt" 2>&1 || true
fi

"${PYTHON_BIN}" -m fluidft.runtime.coordinator \
  --host 0.0.0.0 \
  --port "${coord_port}" \
  --store "${RUN_DIR}/control_store.json" \
  >"${RUN_DIR}/coordinator.log" 2>&1 &
coord_pid="$!"
injector_pid=""
cleanup() {
  if [[ -n "${injector_pid}" ]]; then
    kill "${injector_pid}" 2>/dev/null || true
  fi
  kill "${coord_pid}" 2>/dev/null || true
}
trap cleanup EXIT

"${PYTHON_BIN}" - <<'PY'
import os
import time
from urllib import request

url = os.environ["FLUID_COORDINATOR_URL"].rstrip("/") + "/v1/jobs/bootstrap/state"
for _ in range(120):
    try:
        with request.urlopen(url, timeout=1) as response:
            if response.status == 200:
                raise SystemExit(0)
    except Exception:
        time.sleep(1)
raise SystemExit(f"coordinator did not become reachable: {url}")
PY

if [[ "${FAULT_ENABLED}" == "1" ]]; then
  if [[ "${NPROC_PER_NODE}" -le "${FAULT_RANK}" ]]; then
    echo "FAULT_ENABLED=1 requires NPROC_PER_NODE > FAULT_RANK (${NPROC_PER_NODE} <= ${FAULT_RANK})" >&2
    exit 2
  fi
  "${PYTHON_BIN}" scripts/external_failure_injector.py \
    --coordinator "${FLUID_COORDINATOR_URL}" \
    --job-id "${FLUID_JOB_ID}" \
    --rank "${FAULT_RANK}" \
    --after-step "${FAULT_AFTER_STEP}" \
    --delay-s "${FAULT_DELAY_S}" \
    --log "${RUN_DIR}/external_injector.jsonl" &
  injector_pid="$!"
fi

extra_data_args=(--data-parquet "${DATA_PARQUET}")
if [[ "${SYNTHETIC_DATA}" == "1" ]]; then
  extra_data_args=(--synthetic-data)
fi
extra_control_args=()
if [[ "${SKIP_FINAL_CHECKPOINT}" == "1" ]]; then
  extra_control_args+=(--skip-final-checkpoint)
fi
if [[ "${SAVE_FINAL_MODEL}" == "0" ]]; then
  extra_control_args+=(--no-save-final-model)
fi

if [[ "${NPROC_PER_NODE}" -gt 1 ]]; then
  env -u SLURM_MEM_PER_NODE -u SLURM_MEM_PER_GPU srun --nodes=1 \
    --ntasks=1 \
    --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    --gres="gpu:${NPROC_PER_NODE}" \
    --kill-on-bad-exit=1 \
    --export=ALL \
    "${PYTHON_BIN}" -m torch.distributed.run \
      --standalone \
      --max-restarts "${MAX_RESTARTS}" \
      --nproc-per-node "${NPROC_PER_NODE}" \
      examples/qwen_1_5b/train.py \
      --model "${MODEL_NAME}" \
      --policy examples/qwen_1_5b/policy.yaml \
      --output-dir "${RUN_DIR}" \
      --steps "${STEPS}" \
      --batch-size "${BATCH_SIZE}" \
      --max-len "${MAX_LEN}" \
      --gradient-accumulation "${GRAD_ACCUM}" \
      --lr "${LR}" \
      --checkpoint-every "${CHECKPOINT_EVERY}" \
      --checkpoint-timeout "${CHECKPOINT_TIMEOUT}" \
      --post-heartbeat-sleep "${POST_HEARTBEAT_SLEEP}" \
      "${extra_control_args[@]}" \
      --dp-groups "${DP_GROUPS}" \
      --tp-size "${TP_SIZE}" \
      --pp-size "${PP_SIZE}" \
      --cp-size "${CP_SIZE}" \
      --ep-size "${EP_SIZE}" \
      --fluidft-recovery-transport "${FLUIDFT_RECOVERY_TRANSPORT}" \
      --fluidft-min-dp "${FLUIDFT_MIN_DP}" \
      "${extra_data_args[@]}" \
      --device cuda
else
  env -u SLURM_MEM_PER_NODE -u SLURM_MEM_PER_GPU srun --nodes=1 \
    --ntasks=1 \
    --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    --gres=gpu:1 \
    --kill-on-bad-exit=1 \
    --export=ALL \
    "${PYTHON_BIN}" examples/qwen_1_5b/train.py \
      --model "${MODEL_NAME}" \
      --policy examples/qwen_1_5b/policy.yaml \
      --output-dir "${RUN_DIR}" \
      --steps "${STEPS}" \
      --batch-size "${BATCH_SIZE}" \
      --max-len "${MAX_LEN}" \
      --gradient-accumulation "${GRAD_ACCUM}" \
      --lr "${LR}" \
      --checkpoint-every "${CHECKPOINT_EVERY}" \
      --checkpoint-timeout "${CHECKPOINT_TIMEOUT}" \
      --post-heartbeat-sleep "${POST_HEARTBEAT_SLEEP}" \
      "${extra_control_args[@]}" \
      --dp-groups "${DP_GROUPS}" \
      --tp-size "${TP_SIZE}" \
      --pp-size "${PP_SIZE}" \
      --cp-size "${CP_SIZE}" \
      --ep-size "${EP_SIZE}" \
      --fluidft-recovery-transport "${FLUIDFT_RECOVERY_TRANSPORT}" \
      --fluidft-min-dp "${FLUIDFT_MIN_DP}" \
      "${extra_data_args[@]}" \
      --device cuda
fi

if [[ -n "${injector_pid}" ]]; then
  wait "${injector_pid}" || true
fi

"${PYTHON_BIN}" scripts/summarize_qwen_1_5b_run.py "${RUN_DIR}" --out-dir "${RUN_DIR}" || true
cleanup
trap - EXIT
