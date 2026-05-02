#!/usr/bin/env bash
#SBATCH --job-name=fluidft-scav
#SBATCH --partition=scavenge_gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem-per-cpu=8G
#SBATCH --time=00:10:00
#SBATCH --output=jobs/logs/fluidft_scavenge_gpu_%j.out
#SBATCH --error=jobs/logs/fluidft_scavenge_gpu_%j.err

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
MODE="${1:-${MODE:-smoke}}"
STEPS="${STEPS:-8}"
BATCH_SIZE="${BATCH_SIZE:-16}"
HIDDEN="${HIDDEN:-64}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-4}"

cd "${FLUIDFT_REPO}"
mkdir -p jobs/logs

RUN_DIR="${RUN_DIR:-runs/fluidft/scavenge_gpu/${SLURM_JOB_ID}}"
mkdir -p "${RUN_DIR}/events"

if [[ -f "${FLUIDFT_VENV}/bin/activate" ]]; then
  source "${FLUIDFT_VENV}/bin/activate"
fi
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
export PYTHON_BIN

export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-cluster}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export FLUID_JOB_ID="${FLUID_JOB_ID:-fluidft-scavenge-${SLURM_JOB_ID}-${MODE}}"

master_addr="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
coord_port="${COORD_PORT:-$((47000 + SLURM_JOB_ID % 10000))}"
master_port="${MASTER_PORT:-$((48000 + SLURM_JOB_ID % 10000))}"
export MASTER_ADDR="${MASTER_ADDR:-${master_addr}}"
export MASTER_PORT="${master_port}"
export FLUID_COORDINATOR_URL="http://${master_addr}:${coord_port}"
export RUN_DIR MODE STEPS BATCH_SIZE HIDDEN CHECKPOINT_EVERY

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
else
  echo "nvidia-smi not found" >"${RUN_DIR}/nvidia-smi.txt"
fi

if "${PYTHON_BIN}" scripts/scan_scavenge_gpu.py --json >"${RUN_DIR}/scavenge_gpu_scan.json" 2>"${RUN_DIR}/scavenge_gpu_scan.err"; then
  :
else
  "${PYTHON_BIN}" - <<'PY' >"${RUN_DIR}/scavenge_gpu_scan.json"
import json
import os
from pathlib import Path

err = Path(os.environ["RUN_DIR"]) / "scavenge_gpu_scan.err"
print(json.dumps({"error": err.read_text() if err.exists() else "scan failed"}, indent=2))
PY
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

workload_status=0
case "${MODE}" in
  smoke)
    srun --nodes=1 \
      --ntasks=1 \
      --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
      --gres=gpu:1 \
      --kill-on-bad-exit=1 \
      --export=ALL \
      "${PYTHON_BIN}" scripts/fluidft_scavenge_payload.py \
        --mode smoke \
        --run-dir "${RUN_DIR}" \
        --steps "${STEPS}" \
        --batch-size "${BATCH_SIZE}" \
        --hidden "${HIDDEN}" \
        --checkpoint-every "${CHECKPOINT_EVERY}" || workload_status="$?"
    ;;
  ddp)
    if command -v nvidia-smi >/dev/null 2>&1; then
      detected_gpus="$(nvidia-smi -L | wc -l)"
    else
      detected_gpus="1"
    fi
    export NPROC_PER_NODE="${NPROC_PER_NODE:-${detected_gpus}}"
    srun --nodes="${SLURM_JOB_NUM_NODES}" \
      --ntasks="${SLURM_JOB_NUM_NODES}" \
      --ntasks-per-node=1 \
      --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
      --gres="gpu:${NPROC_PER_NODE}" \
      --kill-on-bad-exit=1 \
      --export=ALL \
      bash -lc '"${PYTHON_BIN}" -m torch.distributed.run --nnodes "${SLURM_JOB_NUM_NODES}" --node-rank "${SLURM_NODEID}" --nproc-per-node "${NPROC_PER_NODE}" --rdzv-backend c10d --rdzv-endpoint "${MASTER_ADDR}:${MASTER_PORT}" --rdzv-id "${FLUID_JOB_ID}" scripts/fluidft_scavenge_payload.py --mode ddp --run-dir "${RUN_DIR}" --steps "${STEPS}" --batch-size "${BATCH_SIZE}" --hidden "${HIDDEN}" --checkpoint-every "${CHECKPOINT_EVERY}"' || workload_status="$?"
    ;;
  *)
    echo "unknown MODE=${MODE}; expected smoke or ddp" >&2
    workload_status=2
    ;;
esac

cleanup
trap - EXIT

"${PYTHON_BIN}" scripts/summarize_fluidft_scavenge_run.py \
  --run-dir "${RUN_DIR}" \
  --mode "${MODE}" \
  --exit-code "${workload_status}" \
  --job-id "${FLUID_JOB_ID}"

exit "${workload_status}"
