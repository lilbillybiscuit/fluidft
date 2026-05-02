#!/usr/bin/env bash
#SBATCH --job-name=qwen-3090-8g
#SBATCH --partition=scavenge
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:rtx3090:4
#SBATCH --mem-per-cpu=10G
#SBATCH --time=00:45:00
#SBATCH --output=jobs/logs/qwen_3090_8g_%j.out
#SBATCH --error=jobs/logs/qwen_3090_8g_%j.err

# 8-GPU rtx3090 multi-node baseline. 2 nodes x 4 rtx3090 each = DP=8.
# No fault injection. Validates the multi-node FluidFT path on rtx3090.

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

OUT="runs/qwen_rtx3090_8g/${SLURM_JOB_ID}"
mkdir -p "${OUT}"
MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
MASTER_PORT=$((50000 + SLURM_JOB_ID % 10000))
export MASTER_ADDR MASTER_PORT

# Multi-node launch: each task is one node, --node-rank from SLURM_NODEID,
# torch.distributed.run with --nproc-per-node=4 fans out the 4 ranks per node.
srun --ntasks=2 --ntasks-per-node=1 --cpus-per-task=8 --gres=gpu:rtx3090:4 \
  --kill-on-bad-exit=0 --label \
  --export=ALL,MASTER_ADDR="${MASTER_ADDR}",MASTER_PORT="${MASTER_PORT}" \
  bash -c "${ROOT}/.venv-cu126/bin/python -m torch.distributed.run \
    --nnodes 2 --node-rank \${SLURM_NODEID} --nproc-per-node 4 \
    --master-addr ${MASTER_ADDR} --master-port ${MASTER_PORT} \
    --max-restarts 0 \
    \"${REPO}/examples/qwen_1_5b/train.py\" \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --policy \"${REPO}/examples/qwen_1_5b/policy.yaml\" \
    --output-dir \"${OUT}\" \
    --steps 16 --batch-size 1 --max-len 256 \
    --checkpoint-every 4 --skip-final-checkpoint --no-save-final-model \
    --dp-groups 8 --tp-size 1 --pp-size 1 --cp-size 1 --ep-size 1 \
    --fluidft-min-dp 1 --device cuda" || true

ls "${OUT}"
echo "=== rtx3090 8-GPU baseline done ==="
