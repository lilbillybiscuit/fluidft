#!/usr/bin/env bash
#SBATCH --job-name=qwen-sca-wide
#SBATCH --partition=scavenge
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2
#SBATCH --mem-per-cpu=10G
#SBATCH --time=00:30:00
#SBATCH --constraint="v100|a5000|a100|rtx3090|rtx2080ti|l40s"
#SBATCH --exclude=r805u36n01,r805u38n01
#SBATCH --output=jobs/logs/qwen_sca_wide_%j.out
#SBATCH --error=jobs/logs/qwen_sca_wide_%j.err

set -euo pipefail
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
if [[ -d "${SUBMIT_DIR}/fluidft" && -f "${SUBMIT_DIR}/fluidft/pyproject.toml" ]]; then REPO="${SUBMIT_DIR}/fluidft"; else REPO="${SUBMIT_DIR}"; fi
ROOT="$(cd "${REPO}/.." && pwd)"
cd "${REPO}"
source ${ROOT}/.venv-cu126/bin/activate
export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_NET_GDR_LEVEL=0 NCCL_SOCKET_FAMILY=AF_INET
export NCCL_SOCKET_IFNAME="^lo,^docker,^usb,^br,^virbr,^tap,^vir"
export TORCH_NCCL_ENABLE_MONITORING=0 TORCH_NCCL_ASYNC_ERROR_HANDLING=1 GLOO_SOCKET_IFNAME=lo
export TOKENIZERS_PARALLELISM=false FLUIDFT_DCP_NO_DIST=1
OUT="runs/qwen_sca_wide/${SLURM_JOB_ID}"; mkdir -p "${OUT}"
MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
MASTER_PORT=$((50000 + SLURM_JOB_ID % 10000))
export MASTER_ADDR MASTER_PORT
# Pick model based on detected GPU memory (probe nvidia-smi from compute node)
MODEL="Qwen/Qwen2.5-1.5B-Instruct"; MAXLEN=256
env -u SLURM_MEM_PER_NODE -u SLURM_MEM_PER_GPU srun --nodes=1 \
  --ntasks=1 --cpus-per-task=4 --gres=gpu:2 \
  --kill-on-bad-exit=0 --export=ALL \
  ${ROOT}/.venv-cu126/bin/python -m torch.distributed.run \
    --standalone --max-restarts 0 --nproc-per-node 2 \
    "${REPO}/examples/qwen_1_5b/train.py" \
    --model "${MODEL}" \
    --policy "${REPO}/examples/qwen_1_5b/policy.yaml" \
    --output-dir "${OUT}" \
    --steps 12 --batch-size 1 --max-len ${MAXLEN} \
    --checkpoint-every 4 --skip-final-checkpoint --no-save-final-model \
    --dp-groups 2 --tp-size 1 --pp-size 1 --cp-size 1 --ep-size 1 \
    --fluidft-min-dp 1 --device cuda || true
ls "${OUT}"
