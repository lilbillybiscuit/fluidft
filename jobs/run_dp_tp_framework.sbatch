#!/usr/bin/env bash
#SBATCH --job-name=fluidft-dptp-framework
#SBATCH --partition=scavenge_gpu
#SBATCH --nodes=3
#SBATCH --ntasks=3
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --time=00:30:00
#SBATCH --output=jobs/logs/dp_tp_framework_%j.out
#SBATCH --error=jobs/logs/dp_tp_framework_%j.err

set -euo pipefail

ROOT="${ROOT:-/vast/palmer/home.mccleary/bnq3/csproj}"
export FLUIDFT_REPO="${FLUIDFT_REPO:-${ROOT}/fluidft}"
export FLUIDFT_VENV="${FLUIDFT_VENV:-${ROOT}/.venv}"

cd "${FLUIDFT_REPO}"
mkdir -p jobs/logs runs/dp_tp_framework
source "${FLUIDFT_VENV}/bin/activate"

export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-cluster}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"

master_addr="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
coord_port="${COORD_PORT:-$((49000 + SLURM_JOB_ID % 10000))}"
export MASTER_ADDR="${MASTER_ADDR:-${master_addr}}"
export MASTER_PORT="${MASTER_PORT:-$((50000 + SLURM_JOB_ID % 10000))}"
export CONTROL_URL="http://${master_addr}:${coord_port}"
export DP="${DP:-3}"
export TP="${TP:-4}"
export TRAIN_STEPS="${TRAIN_STEPS:-40}"
export FRAMEWORK="${FRAMEWORK:-fluidft_dptp}"
export RUN_ID="${RUN_ID:-dptp-${FRAMEWORK}-${SLURM_JOB_ID}}"
export JSONL="${JSONL:-runs/dp_tp_framework/${FRAMEWORK}_${SLURM_JOB_ID}.jsonl}"
export FAULT_ENABLED="${FAULT_ENABLED:-0}"
export FAULT_RANK="${FAULT_RANK:-8}"
export FAULT_RANKS="${FAULT_RANKS:-${FAULT_RANK}}"
export FAULT_AFTER_SECONDS="${FAULT_AFTER_SECONDS:-10}"
export FAULT_PLAN="${FAULT_PLAN:-${FAULT_RANK}@${FAULT_AFTER_SECONDS}}"
export FAULT_SIGNAL="${FAULT_SIGNAL:-SIGKILL}"
export FAULT_WAIT_FOR_RANK_REGISTERED="${FAULT_WAIT_FOR_RANK_REGISTERED:-1}"
export FAULT_WAIT_TIMEOUT="${FAULT_WAIT_TIMEOUT:-180}"
export FAULT_WAIT_POLL_INTERVAL="${FAULT_WAIT_POLL_INTERVAL:-0.1}"
export FLUIDFT_INTENTIONAL_DROP_FRAMEWORKS="${FLUIDFT_INTENTIONAL_DROP_FRAMEWORKS:-fluidft,fluidft_dptp,torchft_dptp}"
export FLUIDFT_PARK_INTENTIONAL_DROPS="${FLUIDFT_PARK_INTENTIONAL_DROPS:-1}"

case "${FRAMEWORK}" in
  fluidft_dptp)
    export TRAIN_SCRIPT="examples/pytorch/15_dp_tp_fluidft_bench.py"
    export TORCH_NCCL_ASYNC_ERROR_HANDLING="${FLUIDFT_TORCH_NCCL_ASYNC_ERROR_HANDLING:-0}"
    export TORCH_NCCL_ENABLE_MONITORING="${FLUIDFT_TORCH_NCCL_ENABLE_MONITORING:-0}"
    ;;
  torchft_dptp)
    export TRAIN_SCRIPT="examples/pytorch/16_dp_tp_torchft_bench.py"
    export TORCHFT_LIGHTHOUSE="${TORCHFT_LIGHTHOUSE:-http://${master_addr}:${TORCHFT_LIGHTHOUSE_PORT:-29510}}"
    export MANAGER_BASE_PORT="${MANAGER_BASE_PORT:-29600}"
    export TORCHFT_GROUP_STORE_BASE="${TORCHFT_GROUP_STORE_BASE:-47000}"
    torchft_lighthouse --bind "0.0.0.0:${TORCHFT_LIGHTHOUSE_PORT:-29510}" --min_replicas "${TORCHFT_MIN_REPLICAS:-2}" \
      >"jobs/logs/torchft_dptp_lighthouse_${SLURM_JOB_ID}.log" 2>&1 &
    lighthouse_pid="$!"
    trap 'kill "${lighthouse_pid}" 2>/dev/null || true' EXIT
    ;;
  *)
    echo "unknown FRAMEWORK=${FRAMEWORK}" >&2
    exit 2
    ;;
esac

python -m fluidft.control.coordinator \
  --host 0.0.0.0 \
  --port "${coord_port}" \
  --export-jsonl "jobs/logs/dp_tp_framework_${SLURM_JOB_ID}.control.jsonl" &
coord_pid="$!"
trap 'kill "${coord_pid}" 2>/dev/null || true; kill "${lighthouse_pid:-}" 2>/dev/null || true' EXIT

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

start_fault_injectors() {
  local plan="${FAULT_PLAN}"
  local entry rank after
  IFS='+' read -r -a fault_list <<< "${plan}"
  for entry in "${fault_list[@]}"; do
    entry="${entry//[[:space:]]/}"
    if [[ -z "${entry}" ]]; then
      continue
    fi
    if [[ "${entry}" == *"@"* ]]; then
      rank="${entry%@*}"
      after="${entry#*@}"
    else
      rank="${entry}"
      after="${FAULT_AFTER_SECONDS}"
    fi
    if [[ -z "${rank}" ]]; then
      continue
    fi
    local args=(
      -m fluidft.control.injector
      --control-url "${CONTROL_URL}"
      --run-id "${RUN_ID}"
      --rank "${rank}"
      --signal "${FAULT_SIGNAL}"
      --after "${after}"
      --wait-timeout "${FAULT_WAIT_TIMEOUT}"
      --wait-poll-interval "${FAULT_WAIT_POLL_INTERVAL}"
    )
    if [[ "${FAULT_WAIT_FOR_RANK_REGISTERED}" == "1" ]]; then
      args+=(--wait-for-rank-registered)
    fi
    python "${args[@]}" >"jobs/logs/inject_${FRAMEWORK}_${SLURM_JOB_ID}_rank${rank}.log" 2>&1 &
  done
}

echo "nodes=${SLURM_JOB_NODELIST} framework=${FRAMEWORK} dp=${DP} tp=${TP} jsonl=${JSONL}"
if [[ "${FAULT_ENABLED}" == "1" ]]; then
  echo "fault injection enabled plan=${FAULT_PLAN} signal=${FAULT_SIGNAL}"
  start_fault_injectors
else
  echo "fault injection disabled"
fi

srun --ntasks="${SLURM_JOB_NUM_NODES}" \
  --ntasks-per-node=1 \
  --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
  --gpus-per-task="${TP}" \
  --kill-on-bad-exit="${KILL_ON_BAD_EXIT:-1}" \
  --export=ALL \
  --label \
  bash -lc 'torchrun --nnodes "${SLURM_JOB_NUM_NODES}" --node-rank "${SLURM_NODEID}" --nproc-per-node "${TP}" --rdzv-backend c10d --rdzv-endpoint "${MASTER_ADDR}:${MASTER_PORT}" --rdzv-id "${RUN_ID}" --no-python bash jobs/run_dp_tp_framework_rank.sh'

echo "wrote ${JSONL}"
