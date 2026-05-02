#!/usr/bin/env bash
# Compare blocking DCP vs NVRx async DCP on the same Qwen 7B + Spider workload.
# Reports the per-step training time and the per-step ckpt cost for each mode.

set -u
cd "$(dirname "$0")/../.."

PY=/home/bq/projects/csproj/fluidft/vendor/pytorch/.venv/bin/python
export PYTHONPATH=.:/home/bq/projects/csproj/nvidia-resiliency-ext/src
export TORCH_NCCL_SHOW_EAGER_INIT_P2P_SERIALIZATION_WARNING=false

OUT_DIR=benchmarks/qwen_spider/results
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
STEPS=${STEPS:-6}
MAX_LEN=${MAX_LEN:-128}

run_one() {
    local mode="$1"
    local extra="$2"
    local ckpt_dir="/tmp/qwen_ckpt_${mode}"
    local log="$OUT_DIR/ckpt_compare_${mode}.log"
    rm -rf "$ckpt_dir"
    mkdir -p "$ckpt_dir"
    echo "=== ckpt mode: $mode ==="
    $PY -m torch.distributed.run --standalone --nproc-per-node 8 \
        benchmarks/qwen_spider/train.py \
        --tp 2 --dp 4 --pp 1 \
        --steps "$STEPS" --fault none \
        --max-len "$MAX_LEN" --model "$MODEL" \
        --ckpt-dir "$ckpt_dir" --ckpt-every 1 $extra \
        --out "$OUT_DIR/ckpt_compare_${mode}.jsonl" \
        > "$log" 2>&1
    local rc=$?
    echo "  exit=$rc"
    grep -E "step\s+[0-9]+ loss|ckpt step" "$log" | head -25
    echo
}

run_one "blocking" ""
run_one "async"    "--async-ckpt"

$PY - <<'EOF'
import json, re, sys
from pathlib import Path

out = Path("benchmarks/qwen_spider/results")
def parse(log):
    text = log.read_text() if log.exists() else ""
    steps = [(int(m.group(1)), int(m.group(2))) for m in
             re.finditer(r"step\s+(\d+)\s+loss=[\d.]+\s+\d+ tok\s+(\d+) ms", text)]
    ckpts = [int(m.group(1)) for m in
             re.finditer(r"ckpt step \d+ in (\d+) ms", text)]
    drain = re.search(r"async ckpt drain on exit:\s+(\d+) ms", text)
    return steps, ckpts, int(drain.group(1)) if drain else 0

for mode in ("blocking", "async"):
    steps, ckpts, drain = parse(out / f"ckpt_compare_{mode}.log")
    if not steps:
        print(f"{mode}: no data")
        continue
    print(f"--- {mode} ---")
    print(f"  step times (ms)         : {[s[1] for s in steps]}")
    print(f"  ckpt save times (ms)    : {ckpts}")
    print(f"  drain on exit (ms)      : {drain}")
    if len(steps) > 1:
        steady_step = sorted(s[1] for s in steps[1:])
        steady_ckpt = sorted(ckpts[1:]) if len(ckpts) > 1 else []
        med_step = steady_step[len(steady_step) // 2]
        med_ckpt = steady_ckpt[len(steady_ckpt) // 2] if steady_ckpt else 0
        last_ckpt = ckpts[-1] if ckpts else 0
        print(f"  steady-state median step: {med_step} ms")
        print(f"  steady-state median ckpt: {med_ckpt} ms")
        print(f"  last ckpt save (cache hot): {last_ckpt} ms")
        print(f"  total (steps + ckpts + drain): {sum(s[1] for s in steps) + sum(ckpts) + drain} ms")
    print()
EOF
