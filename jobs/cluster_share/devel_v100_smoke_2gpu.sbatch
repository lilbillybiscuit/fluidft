#!/usr/bin/env bash
#SBATCH --job-name=fluid-v100
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2
#SBATCH --mem-per-cpu=12G
#SBATCH --time=00:25:00
#SBATCH --constraint="v100"
#SBATCH --output=jobs/logs/v100_smoke_%j.out
#SBATCH --error=jobs/logs/v100_smoke_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source ../.venv-v100/bin/activate

export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1
export NCCL_NET_GDR_LEVEL=0 NCCL_SOCKET_FAMILY=AF_INET
export NCCL_SOCKET_IFNAME="^lo,^docker,^usb,^br,^virbr,^tap,^vir"
export TORCH_NCCL_ENABLE_MONITORING=0 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export GLOO_SOCKET_IFNAME=lo TOKENIZERS_PARALLELISM=false
export FLUIDFT_DCP_NO_DIST=1

OUT=runs/v100_smoke/${SLURM_JOB_ID}
mkdir -p "${OUT}"

env -u SLURM_MEM_PER_NODE -u SLURM_MEM_PER_GPU srun --nodes=1 \
  --ntasks=1 --cpus-per-task=4 --gres=gpu:2 \
  --kill-on-bad-exit=1 --export=ALL \
  ../.venv-v100/bin/python -m torch.distributed.run \
    --standalone --max-restarts 0 --nproc-per-node 2 \
    examples/qwen_1_5b/train.py \
    --model "Qwen/Qwen2.5-0.5B-Instruct" \
    --policy examples/qwen_1_5b/policy.yaml \
    --output-dir "${OUT}" \
    --steps 4 --batch-size 1 --max-len 128 \
    --checkpoint-every 0 --skip-final-checkpoint \
    --no-save-final-model \
    --dp-groups 2 --tp-size 1 --pp-size 1 --cp-size 1 --ep-size 1 \
    --device cuda

echo "=== v100 smoke done ==="
ls "${OUT}"
