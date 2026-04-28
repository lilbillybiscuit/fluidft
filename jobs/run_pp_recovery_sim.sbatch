#!/usr/bin/env bash
#SBATCH --job-name=fluidft-pp-sim
#SBATCH --partition=scavenge_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=4
#SBATCH --mem-per-cpu=8G
#SBATCH --time=00:10:00
#SBATCH --output=jobs/logs/pp_recovery_sim_%j.out
#SBATCH --error=jobs/logs/pp_recovery_sim_%j.err

set -euo pipefail

ROOT="${ROOT:-/vast/palmer/home.mccleary/bnq3/csproj}"
FLUIDFT_REPO="${FLUIDFT_REPO:-${ROOT}/fluidft}"
FLUIDFT_VENV="${FLUIDFT_VENV:-${ROOT}/.venv}"

cd "${FLUIDFT_REPO}"
mkdir -p jobs/logs runs/pp_recovery_sim
source "${FLUIDFT_VENV}/bin/activate"

jsonl="runs/pp_recovery_sim/pp_recovery_sim_${SLURM_JOB_ID}.jsonl"

python examples/pytorch/17_pp_recovery_sim.py \
  --dp "${DP:-1}" \
  --tp "${TP:-1}" \
  --pp "${PP:-4}" \
  --layers "${LAYERS:-32}" \
  --failed-device "${FAILED_DEVICE:-2}" \
  --microbatches "${MICROBATCHES:-4}" \
  --jsonl "${jsonl}"

python -m pytest tests/unit/test_pp_recovery.py tests/unit/test_parallelism_bindings.py -q

echo "wrote ${jsonl}"
