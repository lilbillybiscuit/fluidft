#!/usr/bin/env bash
#SBATCH --job-name=fluidft-dp-tp-demo
#SBATCH --partition=scavenge_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --time=00:20:00
#SBATCH --output=jobs/logs/dp_tp_demo_%j.out
#SBATCH --error=jobs/logs/dp_tp_demo_%j.err

set -euo pipefail

ROOT="${ROOT:-/vast/palmer/home.mccleary/bnq3/csproj}"
FLUIDFT_REPO="${FLUIDFT_REPO:-${ROOT}/fluidft}"
FLUIDFT_VENV="${FLUIDFT_VENV:-${ROOT}/.venv}"

cd "${FLUIDFT_REPO}"
mkdir -p jobs/logs runs/dp_tp_demo
source "${FLUIDFT_VENV}/bin/activate"

export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-cluster}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"

master_addr="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
export MASTER_ADDR="${MASTER_ADDR:-${master_addr}}"
export MASTER_PORT="${MASTER_PORT:-$((52000 + SLURM_JOB_ID % 10000))}"

jsonl="${JSONL:-runs/dp_tp_demo/dp_tp_demo_${SLURM_JOB_ID}.jsonl}"
echo "dp/tp demo nodes=${SLURM_JOB_NODELIST} master=${MASTER_ADDR}:${MASTER_PORT} jsonl=${jsonl}"
nproc="${NPROC_PER_NODE:-$(( ${DP:-2} * ${TP:-2} ))}"

srun --ntasks=1 \
  --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
  --gpus-per-task="${nproc}" \
  --kill-on-bad-exit=1 \
  --export=ALL \
  --label \
  torchrun --standalone --nnodes=1 --nproc-per-node="${nproc}" \
  examples/pytorch/12_dp_tp_demo.py \
    --dp "${DP:-2}" \
    --tp "${TP:-2}" \
    --hidden "${HIDDEN:-256}" \
    --batch "${BATCH:-16}" \
    --steps "${STEPS:-20}" \
    --jsonl "${jsonl}"

echo "wrote ${jsonl}"
