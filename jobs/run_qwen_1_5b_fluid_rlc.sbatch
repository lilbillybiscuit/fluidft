#!/usr/bin/env bash
#SBATCH --job-name=qwen15-fluid-rlc
#SBATCH --partition=scavenge_gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem-per-cpu=12G
#SBATCH --time=01:00:00
#SBATCH --output=jobs/logs/qwen_1_5b_fluid_rlc_%j.out
#SBATCH --error=jobs/logs/qwen_1_5b_fluid_rlc_%j.err

set -euo pipefail

ROOT="${ROOT:-/vast/palmer/home.mccleary/bnq3/csproj}"
FLUIDFT_REPO="${FLUIDFT_REPO:-${ROOT}/fluidft}"
FLUIDFT_VENV="${FLUIDFT_VENV:-${ROOT}/.venv}"

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-1.5B-Instruct}"
STEPS="${STEPS:-8}"
BATCH_SIZE="${BATCH_SIZE:-1}"
MAX_LEN="${MAX_LEN:-256}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
LR="${LR:-2e-5}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-4}"
CHECKPOINT_TIMEOUT="${CHECKPOINT_TIMEOUT:-600}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"

cd "${FLUIDFT_REPO}"
mkdir -p jobs/logs

if [[ -f "${FLUIDFT_VENV}/bin/activate" ]]; then
  source "${FLUIDFT_VENV}/bin/activate"
fi
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"

RUN_DIR="${RUN_DIR:-runs/qwen_1_5b/${SLURM_JOB_ID}}"
mkdir -p "${RUN_DIR}"

export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-cluster}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export MODEL_NAME STEPS BATCH_SIZE MAX_LEN GRAD_ACCUM LR CHECKPOINT_EVERY CHECKPOINT_TIMEOUT RUN_DIR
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
cleanup() {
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

if [[ "${NPROC_PER_NODE}" -gt 1 ]]; then
  env -u SLURM_MEM_PER_NODE -u SLURM_MEM_PER_GPU srun --nodes=1 \
    --ntasks=1 \
    --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    --gres="gpu:${NPROC_PER_NODE}" \
    --kill-on-bad-exit=1 \
    --export=ALL \
    "${PYTHON_BIN}" -m torch.distributed.run \
      --standalone \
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
      --device cuda
fi

cleanup
trap - EXIT
