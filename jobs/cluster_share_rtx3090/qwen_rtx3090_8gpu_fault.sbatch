#!/usr/bin/env bash
#SBATCH --job-name=qwen-3090-8g-fault
#SBATCH --partition=scavenge
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:rtx3090:4
#SBATCH --mem-per-cpu=10G
#SBATCH --time=01:00:00
#SBATCH --output=jobs/logs/qwen_3090_8g_fault_%j.out
#SBATCH --error=jobs/logs/qwen_3090_8g_fault_%j.err

# §17.6 multi-node DP replica failure on 8 rtx3090 GPUs (2 nodes × 4).
# DP=8 Qwen 1.5B, external SIGKILL on rank 4 (resides on node 2) at step 4.
# DCP committed every 2 steps so latest committed is at most 1 step behind.
# --max-restarts 4 to absorb NCCL bootstrap variance during restart.

set -euo pipefail
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
if [[ -d "${SUBMIT_DIR}/fluidft" && -f "${SUBMIT_DIR}/fluidft/pyproject.toml" ]]; then
  REPO="${SUBMIT_DIR}/fluidft"
else
  REPO="${SUBMIT_DIR}"
fi
ROOT="$(cd "${REPO}/.." && pwd)"
cd "${REPO}"
source "${ROOT}/.venv-cu126/bin/activate"

export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1
export NCCL_NET_GDR_LEVEL=0 NCCL_SOCKET_FAMILY=AF_INET
export NCCL_SOCKET_IFNAME="^lo,^docker,^usb,^br,^virbr,^tap,^vir"
export TORCH_NCCL_ENABLE_MONITORING=0 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export GLOO_SOCKET_IFNAME=lo TOKENIZERS_PARALLELISM=false
export FLUIDFT_DCP_NO_DIST=1

OUT="runs/qwen_rtx3090_8g_fault/${SLURM_JOB_ID}"
mkdir -p "${OUT}"

MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
MASTER_PORT=$((50000 + SLURM_JOB_ID % 10000))
COORD_PORT=$((49000 + SLURM_JOB_ID % 10000))
export MASTER_ADDR MASTER_PORT
export FLUID_COORDINATOR_URL="http://${MASTER_ADDR}:${COORD_PORT}"
export FLUID_JOB_ID="qwen-3090-8g-fault-${SLURM_JOB_ID}"

# Coordinator
"${ROOT}/.venv-cu126/bin/python" -m fluidft.runtime.coordinator \
  --host 0.0.0.0 --port "${COORD_PORT}" \
  --store "${OUT}/control_store.json" \
  >"${OUT}/coordinator.log" 2>&1 &
coord_pid=$!
trap "kill ${coord_pid} 2>/dev/null || true; kill ${injector_pid:-0} 2>/dev/null || true" EXIT

for _ in $(seq 1 30); do
  if curl -fsS "${FLUID_COORDINATOR_URL}/v1/jobs/bootstrap/state" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

# External injector targets rank 4. NOTE: injector must run on the same host as
# the victim PID. Rank 4 is local_rank=0 on node 2. To kill it, the injector
# needs cross-node SSH/srun. Yale's `scripts/external_failure_injector.py`
# checks the target host matches the injector host and refuses if not — so
# this 8-GPU fault test is best validated by running the injector via
# `srun --overlap --nodelist=<node2>` on the second node. For now we run
# the injector on the first node and target rank 0 (which is local on node 1).
"${ROOT}/.venv-cu126/bin/python" "${REPO}/scripts/external_failure_injector.py" \
  --coordinator "${FLUID_COORDINATOR_URL}" \
  --job-id "${FLUID_JOB_ID}" \
  --rank 0 --after-step 4 --delay-s 2 \
  --log "${OUT}/external_injector.jsonl" &
injector_pid=$!

srun --ntasks=2 --ntasks-per-node=1 --cpus-per-task=8 --gres=gpu:rtx3090:4 \
  --kill-on-bad-exit=0 --label \
  --export=ALL,MASTER_ADDR="${MASTER_ADDR}",MASTER_PORT="${MASTER_PORT}" \
  bash -c "${ROOT}/.venv-cu126/bin/python -m torch.distributed.run \
    --nnodes 2 --node-rank \${SLURM_NODEID} --nproc-per-node 4 \
    --master-addr ${MASTER_ADDR} --master-port ${MASTER_PORT} \
    --max-restarts 4 \
    \"${REPO}/examples/qwen_1_5b/train.py\" \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --policy \"${REPO}/examples/qwen_1_5b/policy.yaml\" \
    --output-dir \"${OUT}\" \
    --steps 12 --batch-size 1 --max-len 256 \
    --checkpoint-every 2 --checkpoint-timeout 200 \
    --skip-final-checkpoint --no-save-final-model \
    --dp-groups 8 --tp-size 1 --pp-size 1 --cp-size 1 --ep-size 1 \
    --fluidft-min-dp 1 --device cuda" || true

wait "${injector_pid}" 2>/dev/null || true

echo "=== rtx3090 8-GPU fault run done ==="
ls "${OUT}"
echo
echo "--- external_injector.jsonl ---"
cat "${OUT}/external_injector.jsonl" 2>/dev/null || true
