#!/usr/bin/env bash
set -euo pipefail

cd "${FLUIDFT_REPO:?}"
source "${FLUIDFT_VENV:?}/bin/activate"

framework="${FRAMEWORK:?}"
script="${TRAIN_SCRIPT:?}"
rank="${RANK:-${SLURM_PROCID:-}}"
world="${WORLD_SIZE:-${SLURM_NTASKS:-}}"
if [[ -z "${rank}" || -z "${world}" ]]; then
  echo "missing distributed rank metadata: RANK/SLURM_PROCID or WORLD_SIZE/SLURM_NTASKS" >&2
  exit 2
fi

# Direct srun mode gives each process one visible GPU, so ordinal 0 is correct.
# ft_launcher mode exposes the node's GPU set and assigns LOCAL_RANK itself.
if [[ -n "${LOCAL_RANK:-}" ]]; then
  local_rank="${LOCAL_RANK}"
else
  local_rank="${LOCAL_RANK_OVERRIDE:-0}"
fi

trainer_args=(
  "${script}"
  --model "${MODEL_NAME:-Qwen/Qwen2.5-0.5B-Instruct}"
  --steps "${TRAIN_STEPS:-40}"
  --max-len "${MAX_LEN:-192}"
  --batch-per-rank "${BATCH_PER_RANK:-1}"
  --eval-split "${EVAL_SPLIT:-test[:32]}"
  --eval-examples "${EVAL_EXAMPLES:-16}"
  --eval-every "${EVAL_EVERY:-4}"
  --control-url "${CONTROL_URL:?}"
  --run-id "${RUN_ID:?}"
)

if [[ -n "${DATA_PATH:-}" ]]; then
  trainer_args+=(--data "${DATA_PATH}")
fi

case "${framework}" in
  torchft)
    export REPLICA_GROUP_ID="${rank}"
    export NUM_REPLICA_GROUPS="${world}"
    trainer_args+=(
      --manager-port "$(( ${MANAGER_BASE_PORT:-29600} + rank ))"
      --min-replicas "${TORCHFT_MIN_REPLICAS:-1}"
    )
    ;;
  nvrx)
    trainer_args+=(
      --checkpoint-dir "${NVRX_CHECKPOINT_DIR:-/tmp/fluidft_qwen_nvrx_${SLURM_JOB_ID:-manual}}"
      --checkpoint-every "${NVRX_CHECKPOINT_EVERY:-5}"
    )
    ;;
esac

exec python -m fluidft.control.sidecar \
  --control-url "${CONTROL_URL}" \
  --run-id "${RUN_ID}" \
  --rank "${rank}" \
  --world-size "${world}" \
  --local-rank "${local_rank}" \
  --framework "${framework}" \
  -- \
  python "${trainer_args[@]}"
