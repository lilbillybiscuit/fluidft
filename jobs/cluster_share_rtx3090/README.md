# RTX 3090 single-node sbatches (4 GPUs / whole node)

Two scripts targeting `--gres=gpu:rtx3090:4` (full RTX 3090 node).
Both train Qwen 2.5-1.5B-Instruct on GSM8K with DP=4.

## Files

### Single-node 4-GPU (whole rtx3090 node)
1. `qwen_rtx3090_4gpu.sbatch` — clean baseline (no fault). 16 steps,
   DCP every 4 steps. Run first to confirm the cluster path works.
2. `qwen_rtx3090_4gpu_fault.sbatch` — §17.6 DP replica failure demo.
   12 steps, DCP every 2 steps, external SIGKILL on rank 2 at step 4
   via `scripts/external_failure_injector.py`. `--max-restarts 4` so
   TorchElastic can retry from latest committed checkpoint.

### 2-node, 8-GPU (2 × 4-rtx3090 nodes)
3. `qwen_rtx3090_8gpu.sbatch` — multi-node baseline, DP=8 Qwen 1.5B,
   16 steps, DCP every 4. Validates multi-node FluidFT path on rtx3090.
4. `qwen_rtx3090_8gpu_fault.sbatch` — multi-node §17.6 with SIGKILL
   on rank 0 (local to head node so `external_failure_injector.py`
   can deliver it directly). DP=8 → DP=8 restart from committed ckpt.

If you want to target rank 4 (which lives on the second node) for a
true cross-node fault, you'd need to launch the injector on node 2 via
`srun --overlap --nodelist=<node2>`. The current sbatch targets rank 0
to keep it simple — same recovery path is exercised, just with a
different rank id.

## Submission

```bash
cd /gpfs/gibbs/pi/gerstein/bnq3/csproj_gibbs/fluidft
sbatch jobs/cluster_share_rtx3090/qwen_rtx3090_4gpu.sbatch
sbatch jobs/cluster_share_rtx3090/qwen_rtx3090_4gpu_fault.sbatch
```

## Adaptation for the other cluster

If the target cluster's partition or feature names differ, edit at the
top of each file:

- `#SBATCH --partition=scavenge` — change to whatever partition has
  RTX3090 nodes there (e.g. `gpu`, `general`, etc.)
- `#SBATCH --gres=gpu:rtx3090:4` — keep the GPU type but the SLURM
  feature name might differ (some clusters call them `rtx_3090`,
  `nvidia_3090`, or just `gpu:4` with a `--constraint=rtx3090`)

If the cluster does not have a `.venv-cu126` symlink, build one:
```bash
cd /gpfs/gibbs/pi/gerstein/bnq3/csproj_gibbs
python3.11 -m venv .venv-cu126
.venv-cu126/bin/pip install --upgrade pip
.venv-cu126/bin/pip install torch==2.11.0+cu126 --index-url https://download.pytorch.org/whl/cu126
.venv-cu126/bin/pip install transformers datasets pandas pyarrow safetensors
cd fluidft && ../.venv-cu126/bin/pip install -e .
```

The cu126 wheel includes sm_70/75/80/86/89/90 — RTX 3090 (sm_86) is
covered.

## Expected outputs

Each run writes `runs/qwen_rtx3090*/<job_id>/`:
- `summary.json` — losses, parallelism, fluidft metadata, checkpoint list
- `control_store.json` — coordinator events
- `coordinator.log`
- `external_injector.jsonl` (fault run only)
- `checkpoints/step_N/` — DCP committed checkpoints

## Validation criteria

Baseline (`qwen_rtx3090_4gpu.sbatch`):
- 16 entries in `losses`
- `losses[0] > losses[-1]` (monotonic-ish convergence)
- 3+ committed checkpoints

Fault (`qwen_rtx3090_4gpu_fault.sbatch`):
- `external_injector.jsonl` contains `kind: "sigkill_sent"` for rank 2
- `control_store.json` has the fault event captured by the coordinator
- TorchElastic restart event in the .err log
- If restart succeeded: trainer resumes from a committed checkpoint and produces additional losses

For Yale's reference (4× RTX 3090 on r907u24n01):
| Job | Hardware | Steps | Loss range | Wall time |
|---|---|---|---|---|
| 57876196 | RTX 3090 r907u24n01 | 16 | 3.31 → 0.21 | 3m 27s |
