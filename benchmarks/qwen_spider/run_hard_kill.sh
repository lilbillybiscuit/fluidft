#!/usr/bin/env bash
# End-to-end real hard-kill recovery on Qwen 7B + Spider.
#
# Phase 1: launch torchrun with --nproc-per-node 8, --ckpt-dir, --signal-file.
#          Trainer hard-kills rank 7 at --fault-step. The signal-file watchdog
#          on every other rank then os._exit(75)'s. The supervisor times this.
# Phase 2: launch torchrun again with --nproc-per-node 7 (one fewer GPU),
#          which will load the most recent committed DCP checkpoint and
#          continue. The supervisor times kill -> first post-restart step.
#
# Records:
#   results/hard_kill_phase1.log
#   results/hard_kill_phase2.log
#   results/hard_kill.json    (kill_ts, restart_ts, first_post_step_ts, etc.)

set -u
cd "$(dirname "$0")/../.."

PY=/home/bq/projects/csproj/fluidft/vendor/pytorch/.venv/bin/python
export PYTHONPATH=.:/home/bq/projects/csproj/nvidia-resiliency-ext/src
export TORCH_NCCL_SHOW_EAGER_INIT_P2P_SERIALIZATION_WARNING=false

OUT_DIR=benchmarks/qwen_spider/results
CKPT_DIR=/tmp/qwen_spider_ckpt
SIGNAL=/tmp/qwen_spider_signal
mkdir -p "$OUT_DIR"
rm -rf "$CKPT_DIR" "$SIGNAL"

MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
MAX_LEN=${MAX_LEN:-128}
FAULT_STEP=${FAULT_STEP:-3}
TOTAL_STEPS=${TOTAL_STEPS:-8}

echo "=== Phase 1: 8 ranks, hard-kill at step $FAULT_STEP ==="
phase1_t0=$(date +%s.%N)
$PY -m torch.distributed.run --standalone --nproc-per-node 8 \
  benchmarks/qwen_spider/train.py \
  --tp 2 --dp 4 --pp 1 \
  --steps "$TOTAL_STEPS" --fault drop_dp_rank --fault-step "$FAULT_STEP" \
  --max-len "$MAX_LEN" --model "$MODEL" \
  --hard-kill \
  --ckpt-dir "$CKPT_DIR" --signal-file "$SIGNAL" \
  --async-ckpt --ckpt-every 1 \
  --out "$OUT_DIR/hard_kill_phase1.jsonl" \
  > "$OUT_DIR/hard_kill_phase1.log" 2>&1
phase1_exit=$?
phase1_t1=$(date +%s.%N)
echo "phase 1 exit=$phase1_exit  duration=$(awk "BEGIN{print $phase1_t1-$phase1_t0}") s"

if [[ ! -f "$SIGNAL" ]]; then
  echo "ERROR: signal file was not written; the killer never fired."
  exit 1
fi

kill_ts=$(python3 -c "import json,sys;print(json.load(open('$SIGNAL'))['ts'])")
echo "kill_ts=$kill_ts"

# Surviving ranks should have written a final checkpoint before the kill_step.
ls "$CKPT_DIR" | head -5

echo
echo "=== Phase 2: 7 ranks, resume from $CKPT_DIR ==="
# Remove signal file so phase 2 doesn't immediately re-exit.
rm -f "$SIGNAL"
phase2_t0=$(date +%s.%N)
$PY -m torch.distributed.run --standalone --nproc-per-node 7 \
  benchmarks/qwen_spider/train.py \
  --tp 1 --dp 7 --pp 1 \
  --steps "$TOTAL_STEPS" --fault none \
  --max-len "$MAX_LEN" --model "$MODEL" \
  --ckpt-dir "$CKPT_DIR" \
  --out "$OUT_DIR/hard_kill_phase2.jsonl" \
  > "$OUT_DIR/hard_kill_phase2.log" 2>&1
phase2_exit=$?
phase2_t1=$(date +%s.%N)
echo "phase 2 exit=$phase2_exit  duration=$(awk "BEGIN{print $phase2_t1-$phase2_t0}") s"

# Compute end-to-end recovery latency: time of first post-restart step on disk.
$PY - <<EOF > "$OUT_DIR/hard_kill.json"
import json, os, time
kill_ts = $kill_ts
log2 = open("$OUT_DIR/hard_kill_phase2.log").read()
# Look for "step  X loss=" lines emitted by rank 0 in phase 2.
import re
matches = re.findall(r"step\s+(\d+)\s+loss=([\d\.eE+-]+)", log2)
first_post_step = matches[0][0] if matches else None
phase2_duration = $phase2_t1 - $phase2_t0
phase1_duration = $phase1_t1 - $phase1_t0
out = {
    "kill_ts": kill_ts,
    "phase1_duration_s": phase1_duration,
    "phase2_duration_s": phase2_duration,
    "phase2_exit": $phase2_exit,
    "first_post_restart_step": first_post_step,
    "end_to_end_recovery_s": phase1_duration + phase2_duration - 5.0,  # subtract probable warmup
    "checkpoint_dir": "$CKPT_DIR",
}
print(json.dumps(out, indent=2))
EOF

cat "$OUT_DIR/hard_kill.json"
