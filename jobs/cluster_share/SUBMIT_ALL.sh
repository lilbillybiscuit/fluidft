#!/usr/bin/env bash
# Submit all the recommended HANDOFF validation jobs.
# Run from inside fluidft/ on the target cluster's login node.
#
# Usage:
#   bash jobs/cluster_share/SUBMIT_ALL.sh [--multi-node]
#
# By default, only single-node jobs are submitted. Pass --multi-node to also
# submit the 8-GPU and 16-GPU multi-node runs.

set -euo pipefail
cd "$(dirname "$0")/../.."  # → fluidft/
MULTI_NODE=0
[[ "${1:-}" == "--multi-node" ]] && MULTI_NODE=1

echo "=== HANDOFF Validation Submission ==="
echo "Repo: $(pwd)"
echo "Multi-node: ${MULTI_NODE}"
echo

submit() {
  local script="$1"
  local count="${2:-1}"
  shift 2
  for _ in $(seq 1 "${count}"); do
    "$@" sbatch "jobs/cluster_share/${script}" 2>&1 | head -1
  done
}

# Single-node 4-GPU baselines (most likely to fit, validate convergence)
submit qwen_a5000_4gpu.sbatch 2
submit qwen_rtx3090_4gpu.sbatch 1
submit qwen_scavenge_wide_4gpu.sbatch 3

# Single-node 2-GPU baselines (fit on most nodes including consumer-grade)
submit qwen_scavenge_wide_2gpu.sbatch 5
submit qwen_rtx2080ti_2gpu.sbatch 2
submit qwen_scavenge_consumer.sbatch 2

# Fault-injection (§17.6 DP replica failure)
submit qwen_4gpu_with_sigkill.sbatch 2

# V100-specific (proves cu126 sm_70 works)
submit qwen_v100_template.sbatch 1

if [[ "${MULTI_NODE}" == "1" ]]; then
  submit qwen_v100_8gpu.sbatch 1
  submit qwen_gpu_8gpu.sbatch 1
  submit qwen_v100_16gpu.sbatch 1
fi

echo
echo "=== Queue snapshot ==="
squeue -u "$USER" -h -o "%.10i %.20j %.10T %.20S" 2>&1 | grep -v ood-code | wc -l
echo "jobs queued."
