#!/usr/bin/env bash
#SBATCH --job-name=qwen-v100-16g
#SBATCH --partition=scavenge_gpu
#SBATCH --nodes=4
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=2
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=10G
#SBATCH --time=01:30:00
#SBATCH --constraint="v100"
#SBATCH --output=jobs/logs/qwen_v100_16g_%j.out
#SBATCH --error=jobs/logs/qwen_v100_16g_%j.err

set -euo pipefail
ROOT="${ROOT:-$(cd .. && pwd)}"
cd fluidft
source ${ROOT}/.venv-v100/bin/activate
export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1
export NCCL_NET_GDR_LEVEL=0 NCCL_SOCKET_FAMILY=AF_INET
export NCCL_SOCKET_IFNAME="^lo,^docker,^usb,^br,^virbr,^tap,^vir"
export TORCH_NCCL_ENABLE_MONITORING=0 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export GLOO_SOCKET_IFNAME=lo TOKENIZERS_PARALLELISM=false
export FLUIDFT_DCP_NO_DIST=1

OUT=runs/qwen_v100_16g/${SLURM_JOB_ID}
mkdir -p "${OUT}"
MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
MASTER_PORT=$((50000 + SLURM_JOB_ID % 10000))
export MASTER_ADDR MASTER_PORT FLUIDFT_DCP_NO_DIST

srun --ntasks=16 --cpus-per-task=2 --gpus-per-task=1 --gpu-bind=single:1 \
  --kill-on-bad-exit=0 --label \
  --export=ALL,MASTER_ADDR="${MASTER_ADDR}",MASTER_PORT="${MASTER_PORT}" \
  ${ROOT}/.venv-v100/bin/python examples/qwen_1_5b/train.py \
    --model "Qwen/Qwen2.5-1.5B-Instruct" \
    --policy examples/qwen_1_5b/policy.yaml \
    --output-dir "${OUT}" \
    --steps 16 --batch-size 1 --max-len 256 \
    --checkpoint-every 4 --skip-final-checkpoint --no-save-final-model \
    --dp-groups 16 --tp-size 1 --pp-size 1 --cp-size 1 --ep-size 1 \
    --fluidft-min-dp 1 --device cuda || true

ls "${OUT}"
