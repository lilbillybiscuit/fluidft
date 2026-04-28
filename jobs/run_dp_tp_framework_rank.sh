#!/usr/bin/env bash
set -euo pipefail

cd "${FLUIDFT_REPO:?}"
source "${FLUIDFT_VENV:?}/bin/activate"

rank="${RANK:?}"
world="${WORLD_SIZE:?}"
local_rank="${LOCAL_RANK:-0}"
script="${TRAIN_SCRIPT:?}"
framework="${FRAMEWORK:?}"

args=(
  "${script}"
  --dp "${DP:-3}"
  --tp "${TP:-4}"
  --hidden "${HIDDEN:-512}"
  --batch "${BATCH:-16}"
  --steps "${TRAIN_STEPS:-40}"
  --control-url "${CONTROL_URL:?}"
  --run-id "${RUN_ID:?}"
  --jsonl "${JSONL:?}"
)

if [[ "${framework}" == "torchft_dptp" ]]; then
  args+=(
    --min-replicas "${TORCHFT_MIN_REPLICAS:-2}"
    --manager-timeout-seconds "${TORCHFT_MANAGER_TIMEOUT_SECONDS:-300}"
  )
fi

exec python -m fluidft.control.sidecar \
  --control-url "${CONTROL_URL}" \
  --run-id "${RUN_ID}" \
  --rank "${rank}" \
  --world-size "${world}" \
  --local-rank "${local_rank}" \
  --framework "${framework}" \
  -- \
  python "${args[@]}"
