#!/usr/bin/env bash
#SBATCH --job-name=fluid-d-sigkill
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2
#SBATCH --mem-per-cpu=12G
#SBATCH --time=00:25:00
#SBATCH --constraint="a5000|rtx3090|a100"
#SBATCH --output=jobs/logs/devel_sigkill_%j.out
#SBATCH --error=jobs/logs/devel_sigkill_%j.err

# §17.6 DP replica failure on real GPU. DP=2 Qwen 0.5B; external SIGKILL on
# rank 1 after step 4. Survivor (rank 0) hits NCCL timeout, observes the
# coordinator event, and uses DCP to restore from latest committed
# checkpoint (step_4) into a DP=1 layout.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source ../.venv/bin/activate

export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1
export NCCL_NET_GDR_LEVEL=0 NCCL_SOCKET_FAMILY=AF_INET
export NCCL_SOCKET_IFNAME="^lo,^docker,^usb,^br,^virbr,^tap,^vir"
export TORCH_NCCL_ENABLE_MONITORING=0 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export GLOO_SOCKET_IFNAME=lo TOKENIZERS_PARALLELISM=false
export FLUIDFT_DCP_NO_DIST=1

OUT=runs/exp_03/${SLURM_JOB_ID}
mkdir -p "${OUT}"

MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
MASTER_PORT=$((50000 + SLURM_JOB_ID % 10000))
COORD_PORT=$((49000 + SLURM_JOB_ID % 10000))
export MASTER_ADDR MASTER_PORT
export FLUID_COORDINATOR_URL="http://${MASTER_ADDR}:${COORD_PORT}"
export FLUID_JOB_ID="qwen-exp03-${SLURM_JOB_ID}"

../.venv/bin/python -m fluidft.runtime.coordinator \
  --host 0.0.0.0 --port "${COORD_PORT}" \
  --store "${OUT}/control_store.json" \
  >"${OUT}/coordinator.log" 2>&1 &
coord_pid=$!
trap "kill ${coord_pid} 2>/dev/null || true; kill ${injector_pid:-0} 2>/dev/null || true" EXIT

for _ in $(seq 1 60); do
  if curl -fsS "${FLUID_COORDINATOR_URL}/v1/jobs/bootstrap/state" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

../.venv/bin/python scripts/external_failure_injector.py \
  --coordinator "${FLUID_COORDINATOR_URL}" \
  --job-id "${FLUID_JOB_ID}" \
  --rank 1 --after-step 4 --delay-s 2 \
  --log "${OUT}/external_injector.jsonl" &
injector_pid=$!

env -u SLURM_MEM_PER_NODE -u SLURM_MEM_PER_GPU srun --nodes=1 \
  --ntasks=1 --cpus-per-task=4 --gres=gpu:2 \
  --kill-on-bad-exit=0 --export=ALL \
  ../.venv/bin/python -m torch.distributed.run \
    --standalone --max-restarts 1 --nproc-per-node 2 \
    examples/qwen_1_5b/train.py \
    --model "Qwen/Qwen2.5-0.5B-Instruct" \
    --policy examples/qwen_1_5b/policy.yaml \
    --output-dir "${OUT}" \
    --steps 12 --batch-size 1 --max-len 128 \
    --checkpoint-every 2 --checkpoint-timeout 200 \
    --skip-final-checkpoint --no-save-final-model \
    --dp-groups 2 --tp-size 1 --pp-size 1 --cp-size 1 --ep-size 1 \
    --fluidft-min-dp 1 \
    --device cuda || true

wait ${injector_pid} 2>/dev/null || true
../.venv/bin/python scripts/summarize_qwen_1_5b_run.py "${OUT}" --out-dir "${OUT}" || true
echo "=== devel sigkill done ==="
ls "${OUT}"
echo
echo "--- external_injector.jsonl ---"
cat "${OUT}/external_injector.jsonl" 2>/dev/null || true
