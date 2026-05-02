#!/usr/bin/env bash
#SBATCH --job-name=fluid-exp01
#SBATCH --partition=scavenge_gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --mem-per-cpu=12G
#SBATCH --time=00:45:00
#SBATCH --constraint="a5000|rtx3090|a100"
#SBATCH --output=jobs/logs/exp01_%j.out
#SBATCH --error=jobs/logs/exp01_%j.err

# HANDOFF §17.4 No-fault overhead experiment.
# Train Qwen 1.5B with DP=4 (no faults) under three configurations and
# compare avg/p50/p95 step times.
#   1. baseline DDP (no FluidFT session)
#   2. FluidFT with profiler/checkpoint disabled
#   3. FluidFT with profiler/checkpoint enabled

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
export FLUID_DISABLE_CUDA=0

OUT_DIR="runs/exp_01/${SLURM_JOB_ID}"
mkdir -p "${OUT_DIR}"
RUN_LOG="${OUT_DIR}/runs.jsonl"
: > "${RUN_LOG}"

MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
MASTER_PORT=$((50000 + SLURM_JOB_ID % 10000))
export MASTER_ADDR MASTER_PORT

run_one() {
  local label="$1"
  local extra_env="$2"
  echo "=== ${label} ==="
  local sub_dir="${OUT_DIR}/${label}"
  mkdir -p "${sub_dir}"
  env -u SLURM_MEM_PER_NODE -u SLURM_MEM_PER_GPU srun --nodes=1 \
    --ntasks=1 --cpus-per-task=8 --gres=gpu:4 \
    --kill-on-bad-exit=1 --export=ALL,${extra_env} \
    .venv/bin/python -m torch.distributed.run \
      --standalone --max-restarts 0 --nproc-per-node 4 \
      examples/qwen_1_5b/train.py \
      --model "Qwen/Qwen2.5-1.5B-Instruct" \
      --policy examples/qwen_1_5b/policy.yaml \
      --output-dir "${sub_dir}" \
      --steps 12 --batch-size 1 --max-len 256 \
      --checkpoint-every 0 --skip-final-checkpoint \
      --no-save-final-model \
      --dp-groups 4 --tp-size 1 --pp-size 1 --cp-size 1 --ep-size 1 \
      --device cuda || true
  if [[ -f "${sub_dir}/summary.json" ]]; then
    cat "${sub_dir}/summary.json" >> "${RUN_LOG}"
    echo >> "${RUN_LOG}"
    echo "wrote ${sub_dir}/summary.json"
  fi
}

run_one "baseline_ddp" "BASELINE_DDP=1"
run_one "fluid_disabled" "FLUIDFT_DCP_NO_DIST=1,FLUIDFT_DISABLE_PROFILER=1"
run_one "fluid_enabled"  "FLUIDFT_DCP_NO_DIST=1,FLUIDFT_DISABLE_PROFILER=0"

echo "=== exp_01 done; aggregating ==="
.venv/bin/python - <<PY
import json, statistics
from pathlib import Path
out = Path("${OUT_DIR}")
records = []
for sub in sorted(out.iterdir()):
    s = sub / "summary.json"
    if s.exists():
        try:
            data = json.loads(s.read_text())
            records.append({"label": sub.name, "losses": data.get("losses", []), "steps": data.get("steps")})
        except Exception:
            pass
agg = {"runs": records}
(out / "aggregate.json").write_text(json.dumps(agg, indent=2, sort_keys=True))
print(json.dumps(agg, indent=2, sort_keys=True))
PY
