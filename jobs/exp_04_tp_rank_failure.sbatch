#!/usr/bin/env bash
#SBATCH --job-name=fluid-exp04
#SBATCH --partition=scavenge_gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --mem-per-cpu=12G
#SBATCH --time=00:45:00
#SBATCH --constraint="a5000|rtx3090|a100"
#SBATCH --output=jobs/logs/exp04_%j.out
#SBATCH --error=jobs/logs/exp04_%j.err

# HANDOFF §17.7 TP rank failure (central thesis demo).
# Train Qwen 1.5B with DP=2×TP=2 = 4 GPUs and inject a SIGKILL on rank 1
# (a TP rank in dp_index=0). The planner should pick TP shrink/cohort
# reshard, lowering to checkpoint restore if live DTensor reshard fails.

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
ROOT="$(cd .. && pwd)"
source "${ROOT}/.venv/bin/activate"

export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_NET_GDR_LEVEL=0
export NCCL_SOCKET_FAMILY=AF_INET
export NCCL_SOCKET_IFNAME="^lo,^docker,^usb,^br,^virbr,^tap,^vir"
export TORCH_NCCL_ENABLE_MONITORING=0
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export GLOO_SOCKET_IFNAME=lo
export TOKENIZERS_PARALLELISM=false
export FLUIDFT_DCP_NO_DIST=1

OUT_DIR="runs/exp_04/${SLURM_JOB_ID}"
mkdir -p "${OUT_DIR}"

MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
MASTER_PORT=$((50000 + SLURM_JOB_ID % 10000))
COORD_PORT=$((49000 + SLURM_JOB_ID % 10000))
export MASTER_ADDR MASTER_PORT
export FLUID_COORDINATOR_URL="http://${MASTER_ADDR}:${COORD_PORT}"
export FLUID_JOB_ID="qwen-exp04-${SLURM_JOB_ID}"

# Coordinator
.venv/bin/python -m fluidft.runtime.coordinator \
  --host 0.0.0.0 --port "${COORD_PORT}" \
  --store "${OUT_DIR}/control_store.json" \
  >"${OUT_DIR}/coordinator.log" 2>&1 &
coord_pid=$!
trap "kill ${coord_pid} 2>/dev/null || true; kill ${injector_pid:-0} 2>/dev/null || true" EXIT

# Wait for coordinator
for _ in $(seq 1 60); do
  if curl -fsS "${FLUID_COORDINATOR_URL}/v1/jobs/bootstrap/state" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

# Start external SIGKILL injector after step 2 with delay 30s
.venv/bin/python scripts/external_failure_injector.py \
  --coordinator "${FLUID_COORDINATOR_URL}" \
  --job-id "${FLUID_JOB_ID}" \
  --rank 1 --after-step 2 --delay-s 5 \
  --log "${OUT_DIR}/external_injector.jsonl" &
injector_pid=$!

env -u SLURM_MEM_PER_NODE -u SLURM_MEM_PER_GPU srun --nodes=1 \
  --ntasks=1 --cpus-per-task=8 --gres=gpu:4 \
  --kill-on-bad-exit=1 --export=ALL \
  .venv/bin/python -m torch.distributed.run \
    --standalone --max-restarts 1 --nproc-per-node 4 \
    examples/qwen_1_5b/train.py \
    --model "Qwen/Qwen2.5-1.5B-Instruct" \
    --policy examples/qwen_1_5b/policy.yaml \
    --output-dir "${OUT_DIR}" \
    --steps 16 --batch-size 1 --max-len 256 \
    --checkpoint-every 4 --checkpoint-timeout 300 \
    --skip-final-checkpoint --no-save-final-model \
    --dp-groups 2 --tp-size 2 --pp-size 1 --cp-size 1 --ep-size 1 \
    --fluidft-recovery-transport auto --fluidft-min-dp 1 \
    --device cuda || true

wait ${injector_pid} 2>/dev/null || true
.venv/bin/python scripts/summarize_qwen_1_5b_run.py "${OUT_DIR}" --out-dir "${OUT_DIR}" || true

echo "=== exp_04 done ==="
ls "${OUT_DIR}"
