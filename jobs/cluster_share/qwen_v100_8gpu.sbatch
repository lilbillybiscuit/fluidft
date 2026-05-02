#!/usr/bin/env bash
#SBATCH --job-name=qwen-v100-8g
#SBATCH --partition=scavenge_gpu
#SBATCH --nodes=2
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=12G
#SBATCH --time=01:00:00
#SBATCH --constraint="v100"
#SBATCH --exclude=r805u36n01,r805u38n01
#SBATCH --output=jobs/logs/qwen_v100_8g_%j.out
#SBATCH --error=jobs/logs/qwen_v100_8g_%j.err

set -euo pipefail
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
if [[ -d "${SUBMIT_DIR}/fluidft" && -f "${SUBMIT_DIR}/fluidft/pyproject.toml" ]]; then
  REPO="${SUBMIT_DIR}/fluidft"
else
  REPO="${SUBMIT_DIR}"
fi
ROOT="$(cd "${REPO}/.." && pwd)"
cd "${REPO}"

source ${ROOT}/.venv-v100/bin/activate
export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1
export NCCL_NET_GDR_LEVEL=0 NCCL_SOCKET_FAMILY=AF_INET
export NCCL_SOCKET_IFNAME="^lo,^docker,^usb,^br,^virbr,^tap,^vir"
export TORCH_NCCL_ENABLE_MONITORING=0 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export GLOO_SOCKET_IFNAME=lo TOKENIZERS_PARALLELISM=false
export FLUIDFT_DCP_NO_DIST=1

OUT=runs/qwen_v100/${SLURM_JOB_ID}
mkdir -p "${OUT}"
MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
MASTER_PORT=$((50000 + SLURM_JOB_ID % 10000))
export MASTER_ADDR MASTER_PORT FLUIDFT_DCP_NO_DIST

# Wrap the trainer to ensure RANK/WORLD_SIZE/LOCAL_RANK are set from SLURM env
# inside each task. SLURM_PROCID = global rank, SLURM_NTASKS = world,
# SLURM_LOCALID = local rank (within the node).
cat <<'WRAP' > "${OUT}/launch_rank.sh"
#!/usr/bin/env bash
set -euo pipefail
export RANK="${SLURM_PROCID}"
export WORLD_SIZE="${SLURM_NTASKS}"
export LOCAL_RANK="${SLURM_LOCALID}"
exec "$@"
WRAP
chmod +x "${OUT}/launch_rank.sh"

srun --ntasks=8 --cpus-per-task=4 --gpus-per-task=1 --gpu-bind=single:1 \
  --kill-on-bad-exit=0 --label \
  --export=ALL,MASTER_ADDR="${MASTER_ADDR}",MASTER_PORT="${MASTER_PORT}" \
  "${OUT}/launch_rank.sh" \
  ${ROOT}/.venv-v100/bin/python "${REPO}/examples/qwen_1_5b/train.py" \
    --model "Qwen/Qwen2.5-1.5B-Instruct" \
    --policy "${REPO}/examples/qwen_1_5b/policy.yaml" \
    --output-dir "${OUT}" \
    --steps 12 --batch-size 1 --max-len 256 \
    --checkpoint-every 0 --skip-final-checkpoint --no-save-final-model \
    --dp-groups 8 --tp-size 1 --pp-size 1 --cp-size 1 --ep-size 1 \
    --fluidft-min-dp 1 --device cuda || true

ls "${OUT}"
