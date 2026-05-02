#!/usr/bin/env bash
#SBATCH --job-name=qwen-4g-fault
#SBATCH --partition=scavenge
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4
#SBATCH --mem-per-cpu=10G
#SBATCH --time=00:45:00
#SBATCH --constraint="v100|a5000|a100|rtx3090|l40s"
#SBATCH --exclude=r805u36n01,r805u38n01
#SBATCH --output=jobs/logs/qwen_4g_fault_%j.out
#SBATCH --error=jobs/logs/qwen_4g_fault_%j.err

# §17.6 DP replica failure on real GPU. DP=4 Qwen 1.5B; SIGKILL on rank 2 at step 4.
# Use --max-restarts 4 so TorchElastic restarts and restores from latest committed ckpt.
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
OUT=runs/qwen_4g_fault/${SLURM_JOB_ID}; mkdir -p "${OUT}"
MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
MASTER_PORT=$((50000 + SLURM_JOB_ID % 10000))
COORD_PORT=$((49000 + SLURM_JOB_ID % 10000))
export MASTER_ADDR MASTER_PORT
export FLUID_COORDINATOR_URL="http://${MASTER_ADDR}:${COORD_PORT}"
export FLUID_JOB_ID="qwen-4g-fault-${SLURM_JOB_ID}"

${ROOT}/.venv-cu126/bin/python -m fluidft.runtime.coordinator \
  --host 0.0.0.0 --port "${COORD_PORT}" \
  --store "${OUT}/control_store.json" \
  >"${OUT}/coordinator.log" 2>&1 &
coord_pid=$!
trap "kill ${coord_pid} 2>/dev/null || true; kill ${injector_pid:-0} 2>/dev/null || true" EXIT
for _ in $(seq 1 30); do
  if curl -fsS "${FLUID_COORDINATOR_URL}/v1/jobs/bootstrap/state" >/dev/null 2>&1; then break; fi
  sleep 1
done

${ROOT}/.venv-cu126/bin/python ${REPO}/scripts/external_failure_injector.py \
  --coordinator "${FLUID_COORDINATOR_URL}" \
  --job-id "${FLUID_JOB_ID}" \
  --rank 2 --after-step 4 --delay-s 2 \
  --log "${OUT}/external_injector.jsonl" &
injector_pid=$!

env -u SLURM_MEM_PER_NODE -u SLURM_MEM_PER_GPU srun --nodes=1 \
  --ntasks=1 --cpus-per-task=4 --gres=gpu:4 \
  --kill-on-bad-exit=0 --export=ALL \
  ${ROOT}/.venv-cu126/bin/python -m torch.distributed.run \
    --standalone --max-restarts 4 --nproc-per-node 4 \
    "${REPO}/examples/qwen_1_5b/train.py" \
    --model "Qwen/Qwen2.5-1.5B-Instruct" \
    --policy "${REPO}/examples/qwen_1_5b/policy.yaml" \
    --output-dir "${OUT}" \
    --steps 12 --batch-size 1 --max-len 256 \
    --checkpoint-every 2 --checkpoint-timeout 200 \
    --skip-final-checkpoint --no-save-final-model \
    --dp-groups 4 --tp-size 1 --pp-size 1 --cp-size 1 --ep-size 1 \
    --fluidft-min-dp 1 --device cuda || true

wait ${injector_pid} 2>/dev/null || true
ls "${OUT}"
echo "--- external_injector.jsonl ---"
cat "${OUT}/external_injector.jsonl" 2>/dev/null
echo "--- control_store events ---"
cat "${OUT}/control_store.json" 2>/dev/null | python3 -c "import json,sys; d=json.load(sys.stdin); j=list(d.get('jobs',{}).values()); print(f'jobs: {len(j)}'); print('events:',[e.get('kind') for e in (j[0].get('events') if j else [])])" 2>&1
