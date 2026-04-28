#!/usr/bin/env bash
#SBATCH --job-name=fluidft-qwen-control
#SBATCH --partition=scavenge_gpu
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=2
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=10G
#SBATCH --time=01:00:00
#SBATCH --output=jobs/logs/qwen_control_%j.out
#SBATCH --error=jobs/logs/qwen_control_%j.err

set -euo pipefail

ROOT="${ROOT:-/vast/palmer/home.mccleary/bnq3/csproj}"
export FLUIDFT_REPO="${FLUIDFT_REPO:-${ROOT}/fluidft}"
export FLUIDFT_VENV="${FLUIDFT_VENV:-${ROOT}/.venv}"

cd "${FLUIDFT_REPO}"
mkdir -p jobs/logs
source "${FLUIDFT_VENV}/bin/activate"

export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-cluster}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"

master_addr="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
coord_port="${COORD_PORT:-$((43000 + SLURM_JOB_ID % 10000))}"
export MASTER_ADDR="${MASTER_ADDR:-${master_addr}}"
export MASTER_PORT="${MASTER_PORT:-$((44000 + SLURM_JOB_ID % 10000))}"
export CONTROL_URL="http://${master_addr}:${coord_port}"
export RUN_ID_BASE="${RUN_ID_BASE:-qwen-control-${SLURM_JOB_ID}}"
export MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-0.5B-Instruct}"
if [[ -z "${DATA_PATH:-}" && -f "${ROOT}/rltest/data/gsm8k/train.parquet" ]]; then
  export DATA_PATH="${ROOT}/rltest/data/gsm8k/train.parquet"
fi
export TRAIN_STEPS="${TRAIN_STEPS:-40}"
export MAX_LEN="${MAX_LEN:-192}"
export BATCH_PER_RANK="${BATCH_PER_RANK:-1}"
export FAULT_RANK="${FAULT_RANK:-1}"
export FAULT_AFTER_SECONDS="${FAULT_AFTER_SECONDS:-90}"
export FAULT_SIGNAL="${FAULT_SIGNAL:-SIGKILL}"
export FAULT_ENABLED="${FAULT_ENABLED:-1}"
export FAULT_WAIT_FOR_RANK_REGISTERED="${FAULT_WAIT_FOR_RANK_REGISTERED:-1}"
export FAULT_WAIT_TIMEOUT="${FAULT_WAIT_TIMEOUT:-180}"
export FAULT_WAIT_POLL_INTERVAL="${FAULT_WAIT_POLL_INTERVAL:-0.1}"
export MODES="${MODES:-baseline_ddp,torchft,fluidft}"

echo "allocation nodes=${SLURM_JOB_NODELIST}"
echo "ntasks=${SLURM_NTASKS} model=${MODEL_NAME} modes=${MODES}"
echo "data=${DATA_PATH:-huggingface:gsm8k}"
echo "torch master=${MASTER_ADDR}:${MASTER_PORT}"
echo "coordinator=${CONTROL_URL}"

python -m fluidft.control.coordinator \
  --host 0.0.0.0 \
  --port "${coord_port}" \
  --export-jsonl "jobs/logs/qwen_control_${SLURM_JOB_ID}.jsonl" &
coord_pid="$!"
trap 'kill "${coord_pid}" 2>/dev/null || true' EXIT

python - <<'PY'
import os
import time
import requests

url = os.environ["CONTROL_URL"] + "/healthz"
for _ in range(120):
    try:
        if requests.get(url, timeout=1).ok:
            raise SystemExit(0)
    except Exception:
        time.sleep(1)
raise SystemExit(f"coordinator did not become healthy: {url}")
PY

python - <<'PY'
import os
from transformers import AutoTokenizer, AutoModelForCausalLM

model = os.environ["MODEL_NAME"]
AutoTokenizer.from_pretrained(model)
AutoModelForCausalLM.from_pretrained(model)
print(f"prefetched {model}", flush=True)
PY

start_fault_injector() {
  local mode="$1"
  local args=(
    -m fluidft.control.injector
    --control-url "${CONTROL_URL}"
    --run-id "${RUN_ID}"
    --rank "${FAULT_RANK}"
    --signal "${FAULT_SIGNAL}"
    --after "${FAULT_AFTER_SECONDS}"
  )
  if [[ "${FAULT_WAIT_FOR_RANK_REGISTERED:-0}" == "1" ]]; then
    args+=(
      --wait-for-rank-registered
      --wait-timeout "${FAULT_WAIT_TIMEOUT}"
      --wait-poll-interval "${FAULT_WAIT_POLL_INTERVAL}"
    )
  fi
  python "${args[@]}" >"jobs/logs/inject_${mode}_${SLURM_JOB_ID}.log" 2>&1 &
}

start_c10d_store() {
  python - <<'PY' &
import os
import time
from datetime import timedelta

from torch.distributed import TCPStore

store = TCPStore(
    host_name="0.0.0.0",
    port=int(os.environ["MASTER_PORT"]),
    is_master=True,
    wait_for_workers=False,
    timeout=timedelta(seconds=float(os.environ.get("FLUIDFT_TCPSTORE_TIMEOUT_SECONDS", "120"))),
)
print(f"external TCPStore listening on 0.0.0.0:{os.environ['MASTER_PORT']}", flush=True)
while True:
    time.sleep(3600)
PY
  c10d_store_pid="$!"
  export FLUIDFT_EXTERNAL_TCPSTORE=1
  sleep 2
}

run_sidecar_mode() {
  local mode="$1"
  export RUN_ID="${RUN_ID_BASE}-${mode}"
  export FRAMEWORK="${mode}"

  case "${mode}" in
    baseline_ddp)
      export TRAIN_SCRIPT="examples/pytorch/08_qwen_baseline.py"
      ;;
    torchft)
      export TRAIN_SCRIPT="examples/pytorch/10_qwen_torchft.py"
      export TORCHFT_LIGHTHOUSE="http://${master_addr}:${TORCHFT_LIGHTHOUSE_PORT:-29510}"
      export MANAGER_BASE_PORT="${MANAGER_BASE_PORT:-29600}"
      if ! command -v torchft_lighthouse >/dev/null 2>&1; then
        echo "skip torchft: torchft_lighthouse is not on PATH"
        return 0
      fi
      torchft_lighthouse --bind "0.0.0.0:${TORCHFT_LIGHTHOUSE_PORT:-29510}" --min_replicas 1 \
        >"jobs/logs/torchft_lighthouse_${SLURM_JOB_ID}.log" 2>&1 &
      lighthouse_pid="$!"
      ;;
    fluidft)
      export TRAIN_SCRIPT="examples/pytorch/11_qwen_fluidft.py"
      start_c10d_store >"jobs/logs/c10d_store_${SLURM_JOB_ID}.log" 2>&1
      ;;
    nvrx)
      export TRAIN_SCRIPT="examples/pytorch/09_qwen_nvrx.py"
      if ! python - <<'PY'
import importlib.util
raise SystemExit(0 if importlib.util.find_spec("nvidia_resiliency_ext") else 1)
PY
      then
        echo "skip nvrx: nvidia_resiliency_ext is not installed"
        return 0
      fi
      export FT_LAUNCHER="${FT_LAUNCHER:-$(command -v ft_launcher || true)}"
      if [[ -z "${FT_LAUNCHER}" ]]; then
        echo "skip nvrx: ft_launcher is not on PATH"
        return 0
      fi
      ;;
    *)
      echo "unknown mode: ${mode}" >&2
      return 2
      ;;
  esac

  echo "start mode=${mode} run_id=${RUN_ID}"
  if [[ "${FAULT_ENABLED}" == "1" ]]; then
    start_fault_injector "${mode}"
  else
    echo "fault injection disabled for mode=${mode}"
  fi
  set +e
  if [[ "${mode}" == "nvrx" ]]; then
    nodes="${SLURM_JOB_NUM_NODES:-1}"
    nproc="${NVRX_NPROC_PER_NODE:-}"
    if [[ -z "${nproc}" && "${SLURM_GPUS_ON_NODE:-}" =~ ^[0-9]+$ ]]; then
      nproc="${SLURM_GPUS_ON_NODE}"
    fi
    if [[ -z "${nproc}" ]]; then
      nproc="$(( (${SLURM_NTASKS:-1} + nodes - 1) / nodes ))"
    fi
    launcher_args=(
      --nnodes "${nodes}"
      --nproc-per-node "${nproc}"
      --max-restarts "${NVRX_MAX_RESTARTS:-3}"
      --monitor-interval "${NVRX_MONITOR_INTERVAL:-1}"
      --ft-initial-rank-heartbeat-timeout "${NVRX_INITIAL_HEARTBEAT_TIMEOUT:-30}"
      --ft-rank-heartbeat-timeout "${NVRX_HEARTBEAT_TIMEOUT:-10}"
    )
    if [[ "${nodes}" == "1" ]]; then
      launcher_args+=(--standalone)
    else
      launcher_args+=(
        --rdzv-backend c10d
        --rdzv-endpoint "${MASTER_ADDR}:${MASTER_PORT}"
        --rdzv-id "${RUN_ID}"
      )
    fi
    echo "nvrx ft_launcher=${FT_LAUNCHER} nodes=${nodes} nproc_per_node=${nproc}"
    srun --ntasks="${nodes}" \
      --ntasks-per-node=1 \
      --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
      --gpus-per-task="${nproc}" \
      --gpu-bind=none \
      --kill-on-bad-exit=0 \
      --export=ALL \
      --label \
      "${FT_LAUNCHER}" "${launcher_args[@]}" --no-python bash jobs/run_qwen_control_rank.sh
  elif [[ "${mode}" == "torchft" ]]; then
    nodes="${SLURM_JOB_NUM_NODES:-1}"
    nproc="${TORCHFT_NPROC_PER_NODE:-}"
    if [[ -z "${nproc}" && "${SLURM_GPUS_ON_NODE:-}" =~ ^[0-9]+$ ]]; then
      nproc="${SLURM_GPUS_ON_NODE}"
    fi
    if [[ -z "${nproc}" ]]; then
      nproc="$(( (${SLURM_NTASKS:-1} + nodes - 1) / nodes ))"
    fi
    if [[ "${TORCHFT_DIRECT_SRUN:-0}" == "1" ]]; then
      echo "torchft direct srun ntasks=${SLURM_NTASKS} nodes=${nodes}"
      srun --ntasks="${SLURM_NTASKS}" \
        --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
        --gpus-per-task=1 \
        --gpu-bind=single:1 \
        --kill-on-bad-exit=0 \
        --export=ALL \
        --label \
        bash jobs/run_qwen_control_rank.sh
    elif [[ "${nodes}" == "1" ]]; then
      echo "torchft torchrun nodes=${nodes} nproc_per_node=${nproc}"
      srun --ntasks=1 \
        --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
        --gpus-per-task="${nproc}" \
        --kill-on-bad-exit=1 \
        --export=ALL \
        --label \
        torchrun --standalone --nnodes=1 --nproc-per-node="${nproc}" --max-restarts="${TORCHFT_MAX_RESTARTS:-0}" --no-python bash jobs/run_qwen_control_rank.sh
    else
      echo "torchft torchrun nodes=${nodes} nproc_per_node=${nproc}"
      srun --ntasks="${nodes}" \
        --ntasks-per-node=1 \
        --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
        --gpus-per-task="${nproc}" \
        --kill-on-bad-exit=1 \
        --export=ALL,TORCHFT_NPROC_PER_NODE="${nproc}" \
        --label \
        bash -lc 'torchrun --nnodes "${SLURM_JOB_NUM_NODES}" --node-rank "${SLURM_NODEID}" --nproc-per-node "${TORCHFT_NPROC_PER_NODE}" --max-restarts="${TORCHFT_MAX_RESTARTS:-0}" --rdzv-backend c10d --rdzv-endpoint "${MASTER_ADDR}:${MASTER_PORT}" --rdzv-id "${RUN_ID}" --no-python bash jobs/run_qwen_control_rank.sh'
    fi
  else
    kill_on_bad_exit=1
    if [[ "${mode}" == "fluidft" ]]; then
      # Intentional FluidFT drops park/return zero via the sidecar. Non-zero exits
      # indicate unrecoverable setup/runtime failures and should not leave srun hung.
      kill_on_bad_exit="${FLUIDFT_KILL_ON_BAD_EXIT:-1}"
    fi
    srun --ntasks="${SLURM_NTASKS}" \
      --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
      --gpus-per-task=1 \
      --gpu-bind=single:1 \
      --kill-on-bad-exit="${kill_on_bad_exit}" \
      --export=ALL \
      --label \
      bash jobs/run_qwen_control_rank.sh
  fi
  status="$?"
  set -e
  echo "mode=${mode} status=${status}"

  if [[ "${mode}" == "torchft" && -n "${lighthouse_pid:-}" ]]; then
    kill "${lighthouse_pid}" 2>/dev/null || true
    wait "${lighthouse_pid}" 2>/dev/null || true
    unset lighthouse_pid
  fi
  if [[ -n "${c10d_store_pid:-}" ]]; then
    kill "${c10d_store_pid}" 2>/dev/null || true
    wait "${c10d_store_pid}" 2>/dev/null || true
    unset c10d_store_pid
    unset FLUIDFT_EXTERNAL_TCPSTORE
  fi

  return "${status}"
}

IFS=',' read -r -a mode_list <<<"${MODES}"
failed_modes=()
for mode in "${mode_list[@]}"; do
  run_sidecar_mode "${mode}" || failed_modes+=("${mode}")
done

echo "coordinator events: jobs/logs/qwen_control_${SLURM_JOB_ID}.jsonl"
if (( ${#failed_modes[@]} > 0 )); then
  echo "failed modes: ${failed_modes[*]}"
  if [[ "${ALLOW_MODE_FAILURES:-0}" != "1" ]]; then
    exit 1
  fi
fi
