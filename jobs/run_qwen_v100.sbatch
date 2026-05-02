#!/usr/bin/env bash
#SBATCH --job-name=qwen-v100
#SBATCH --partition=scavenge_gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --mem-per-cpu=12G
#SBATCH --time=01:00:00
#SBATCH --constraint="v100"
#SBATCH --exclude=r805u36n01,r805u38n01
#SBATCH --output=jobs/logs/qwen_v100_%j.out
#SBATCH --error=jobs/logs/qwen_v100_%j.err

# V100-compatible Qwen 1.5B SFT on GSM8K via the cu118 venv (.venv-v100).
# All env vars overridable like the cu128 sbatch:
#   NPROC_PER_NODE, DP_GROUPS, TP_SIZE, PP_SIZE, CP_SIZE, EP_SIZE, STEPS,
#   FAULT_ENABLED, FAULT_RANK, FAULT_AFTER_STEP, MODEL_NAME, MAX_LEN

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
FLUIDFT_VENV="${FLUIDFT_VENV:-${ROOT}/.venv-cu126}"

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-1.5B-Instruct}"
STEPS="${STEPS:-12}"
BATCH_SIZE="${BATCH_SIZE:-1}"
MAX_LEN="${MAX_LEN:-256}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
LR="${LR:-2e-5}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-0}"
CHECKPOINT_TIMEOUT="${CHECKPOINT_TIMEOUT:-600}"
SKIP_FINAL_CHECKPOINT="${SKIP_FINAL_CHECKPOINT:-1}"
SAVE_FINAL_MODEL="${SAVE_FINAL_MODEL:-0}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
MAX_RESTARTS="${MAX_RESTARTS:-1}"
DP_GROUPS="${DP_GROUPS:-4}"
TP_SIZE="${TP_SIZE:-1}"
PP_SIZE="${PP_SIZE:-1}"
CP_SIZE="${CP_SIZE:-1}"
EP_SIZE="${EP_SIZE:-1}"
FLUIDFT_LIVE_RESHARD="${FLUIDFT_LIVE_RESHARD:-1}"
FLUIDFT_RECOVERY_TRANSPORT="${FLUIDFT_RECOVERY_TRANSPORT:-auto}"
FLUIDFT_MIN_DP="${FLUIDFT_MIN_DP:-1}"
DATA_PARQUET="${DATA_PARQUET:-${ROOT}/rltest/data/gsm8k/train.parquet}"
SYNTHETIC_DATA="${SYNTHETIC_DATA:-0}"
FLUIDFT_DCP_NO_DIST="${FLUIDFT_DCP_NO_DIST:-1}"
FAULT_ENABLED="${FAULT_ENABLED:-0}"
FAULT_RANK="${FAULT_RANK:-1}"
FAULT_AFTER_STEP="${FAULT_AFTER_STEP:-2}"
FAULT_DELAY_S="${FAULT_DELAY_S:-0}"

cd "${FLUIDFT_REPO}"
mkdir -p jobs/logs

source "${FLUIDFT_VENV}/bin/activate"
PYTHON_BIN="${FLUIDFT_VENV}/bin/python"

RUN_DIR="${RUN_DIR:-runs/qwen_v100/${SLURM_JOB_ID}}"
mkdir -p "${RUN_DIR}"

export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1
export NCCL_NET_GDR_LEVEL=0 NCCL_SOCKET_FAMILY=AF_INET
export NCCL_SOCKET_IFNAME="^lo,^docker,^usb,^br,^virbr,^tap,^vir"
export TORCH_NCCL_ENABLE_MONITORING=0 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export GLOO_SOCKET_IFNAME=lo
export TOKENIZERS_PARALLELISM=false
export MODEL_NAME STEPS BATCH_SIZE MAX_LEN GRAD_ACCUM LR CHECKPOINT_EVERY CHECKPOINT_TIMEOUT RUN_DIR DATA_PARQUET MAX_RESTARTS
export SKIP_FINAL_CHECKPOINT SAVE_FINAL_MODEL
export FLUIDFT_LIVE_RESHARD FLUIDFT_RECOVERY_TRANSPORT FLUIDFT_MIN_DP
export DP_GROUPS TP_SIZE PP_SIZE CP_SIZE EP_SIZE
export FLUIDFT_DCP_NO_DIST
export FLUID_JOB_ID="${FLUID_JOB_ID:-qwen-v100-${SLURM_JOB_ID}}"

master_addr="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
coord_port="${COORD_PORT:-$((49000 + SLURM_JOB_ID % 10000))}"
master_port="${MASTER_PORT:-$((50000 + SLURM_JOB_ID % 10000))}"
export MASTER_ADDR="${MASTER_ADDR:-${master_addr}}"
export MASTER_PORT="${master_port}"
export FLUID_COORDINATOR_URL="http://${master_addr}:${coord_port}"

"${PYTHON_BIN}" - <<'PY' >"${RUN_DIR}/env.json"
import json, os
print(json.dumps(dict(sorted(os.environ.items())), indent=2, sort_keys=True))
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  { nvidia-smi -L; echo; nvidia-smi; } >"${RUN_DIR}/nvidia-smi.txt" 2>&1 || true
fi

"${PYTHON_BIN}" -m fluidft.runtime.coordinator \
  --host 0.0.0.0 --port "${coord_port}" \
  --store "${RUN_DIR}/control_store.json" \
  >"${RUN_DIR}/coordinator.log" 2>&1 &
coord_pid="$!"
injector_pid=""
cleanup() {
  [[ -n "${injector_pid}" ]] && kill "${injector_pid}" 2>/dev/null || true
  kill "${coord_pid}" 2>/dev/null || true
}
trap cleanup EXIT

for _ in $(seq 1 60); do
  if curl -fsS "${FLUID_COORDINATOR_URL}/v1/jobs/bootstrap/state" >/dev/null 2>&1; then break; fi
  sleep 1
done

if [[ "${FAULT_ENABLED}" == "1" ]]; then
  "${PYTHON_BIN}" scripts/external_failure_injector.py \
    --coordinator "${FLUID_COORDINATOR_URL}" \
    --job-id "${FLUID_JOB_ID}" \
    --rank "${FAULT_RANK}" --after-step "${FAULT_AFTER_STEP}" --delay-s "${FAULT_DELAY_S}" \
    --log "${RUN_DIR}/external_injector.jsonl" &
  injector_pid="$!"
fi

extra_data=()
if [[ "${SYNTHETIC_DATA}" == "1" ]]; then
  extra_data=(--synthetic-data)
else
  extra_data=(--data-parquet "${DATA_PARQUET}")
fi
extra_ctrl=()
[[ "${SKIP_FINAL_CHECKPOINT}" == "1" ]] && extra_ctrl+=(--skip-final-checkpoint)
[[ "${SAVE_FINAL_MODEL}" == "0" ]] && extra_ctrl+=(--no-save-final-model)

env -u SLURM_MEM_PER_NODE -u SLURM_MEM_PER_GPU srun --nodes=1 \
  --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
  --gres="gpu:${NPROC_PER_NODE}" \
  --kill-on-bad-exit=0 --export=ALL \
  "${PYTHON_BIN}" -m torch.distributed.run \
    --standalone --max-restarts "${MAX_RESTARTS}" \
    --nproc-per-node "${NPROC_PER_NODE}" \
    examples/qwen_1_5b/train.py \
    --model "${MODEL_NAME}" \
    --policy examples/qwen_1_5b/policy.yaml \
    --output-dir "${RUN_DIR}" \
    --steps "${STEPS}" --batch-size "${BATCH_SIZE}" --max-len "${MAX_LEN}" \
    --gradient-accumulation "${GRAD_ACCUM}" --lr "${LR}" \
    --checkpoint-every "${CHECKPOINT_EVERY}" --checkpoint-timeout "${CHECKPOINT_TIMEOUT}" \
    "${extra_ctrl[@]}" \
    --dp-groups "${DP_GROUPS}" --tp-size "${TP_SIZE}" --pp-size "${PP_SIZE}" \
    --cp-size "${CP_SIZE}" --ep-size "${EP_SIZE}" \
    --fluidft-recovery-transport "${FLUIDFT_RECOVERY_TRANSPORT}" \
    --fluidft-min-dp "${FLUIDFT_MIN_DP}" \
    "${extra_data[@]}" --device cuda || true

[[ -n "${injector_pid}" ]] && wait "${injector_pid}" || true
"${PYTHON_BIN}" scripts/summarize_qwen_1_5b_run.py "${RUN_DIR}" --out-dir "${RUN_DIR}" || true
cleanup
trap - EXIT
echo "=== qwen-v100 done ==="
ls "${RUN_DIR}"
