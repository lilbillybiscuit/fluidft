# FluidFT SLURM Job Manifest

A drop-in set of SLURM batch scripts for running HANDOFF.md validation
on a shared filesystem. Each script is self-contained: it discovers the
repo via `SLURM_SUBMIT_DIR`, picks the right venv, and writes results to
`runs/<group>/<job_id>/`.

## Prerequisites (already satisfied on this filesystem)

- `/gpfs/gibbs/pi/gerstein/bnq3/csproj_gibbs/.venv-cu126/` — preferred
  Python venv. `torch==2.11.0+cu126` includes sm_70/75/80/86/89/90 so it
  runs on V100, RTX2080Ti, RTX3090, A5000, A100, L40S, H100.
- `/gpfs/gibbs/pi/gerstein/bnq3/csproj_gibbs/.venv-v100/` — fallback for
  cu118. Use only if cu126 doesn't work on the cluster's driver.
- GSM8K parquet at `/gpfs/gibbs/pi/gerstein/bnq3/csproj_gibbs/rltest/data/gsm8k/train.parquet`.
- HF model cache: set `HF_HOME` if not already; first run will download
  `Qwen/Qwen2.5-1.5B-Instruct` (~3 GB) or `Qwen/Qwen2.5-0.5B-Instruct` (~1 GB).

## Submission

```bash
cd /gpfs/gibbs/pi/gerstein/bnq3/csproj_gibbs/fluidft
sbatch jobs/cluster_share/<script-name>.sbatch
```

Each script accepts environment variable overrides where applicable
(see `qwen_v100_template.sbatch` for the most parameterized form).

## Recommended submission order (by priority)

If you have GPU headroom on a non-Yale cluster, run these first — they
fill the biggest validation gaps:

1. **8-GPU multi-node baseline** (`qwen_gpu_8gpu.sbatch`,
   `qwen_v100_8gpu.sbatch`) — DP=8 Qwen 1.5B, no fault. Validates
   FluidFT session at 8-GPU scale on real hardware.
2. **16-GPU V100** (`qwen_v100_16gpu.sbatch`) — DP=16 Qwen 1.5B,
   matches the HANDOFF "central thesis demo" cluster size.
3. **4-GPU + SIGKILL** (`qwen_4gpu_with_sigkill.sbatch`) — drives §17.6
   DP replica failure end-to-end with the external injector.

## Script catalog

### Single-node, 4-GPU baselines

- `qwen_a5000_4gpu.sbatch` — `--gres=gpu:a5000:4`, scavenge, Qwen 1.5B 16 steps.
- `qwen_rtx3090_4gpu.sbatch` — `--gres=gpu:rtx3090:4`, scavenge, Qwen 1.5B 16 steps.
- `qwen_gpu_part_4gpu.sbatch` — `--partition=gpu`, mixed constraint, Qwen 1.5B 12 steps.
- `qwen_scavenge_wide_4gpu.sbatch` — `--partition=scavenge`, mixed constraint v100|a5000|a100|rtx3090|l40s.
- `qwen_scavenge_4gpu.sbatch` — same idea, 12-step variant.

### Single-node, 2-GPU baselines

- `qwen_scavenge_2gpu.sbatch` — wide constraint 2-GPU on scavenge.
- `qwen_scavenge_wide_2gpu.sbatch` — broadest constraint including rtx2080ti.
- `qwen_scavenge_consumer.sbatch` — `rtx3090|rtx2080ti|a5000` only.
- `qwen_rtx2080ti_2gpu.sbatch` — `--gres=gpu:rtx2080ti:2`, Qwen 0.5B (memory-fits).
- `devel_dp2_baseline.sbatch` — gpu_devel partition (fast turnaround for smoke testing).

### Multi-node (≥8 GPU)

- `qwen_v100_8gpu.sbatch` — 2 nodes × 4× V100 = 8 GPU. Uses the launch_rank.sh wrapper to set RANK/WORLD_SIZE per task.
- `qwen_gpu_8gpu.sbatch` — 2 nodes × 4 GPU on the `gpu` partition.
- `qwen_v100_16gpu.sbatch` — 4 nodes × 4× V100 = 16 GPU.

### Fault-injection runs (§17.6 DP replica failure)

- `qwen_4gpu_with_sigkill.sbatch` — DP=4, SIGKILL on rank 2 at step 4 via
  `scripts/external_failure_injector.py`. `--max-restarts 2` so TorchElastic
  can attempt restart from latest committed DCP checkpoint.
- `devel_dp2_sigkill.sbatch` — same but on `gpu_devel` for fast feedback.
- `devel_dp2_degrade.sbatch` — degrade event injection (slow rank, alpha=0.5).

### V100-specific (sm_70)

- `qwen_v100_template.sbatch` — fully parameterized. Set
  `NPROC_PER_NODE=4 DP_GROUPS=4 STEPS=12 ...` then sbatch.
- `qwen_v100_8gpu.sbatch` / `qwen_v100_16gpu.sbatch` — multi-node V100.
- `devel_v100_smoke_2gpu.sbatch` — gpu_devel V100 smoke.

### HANDOFF §17 experiment runners

- `exp_01_no_fault_overhead.sbatch` — §17.4 no-fault overhead.
- `exp_04_tp_rank_failure.sbatch` — §17.7 central thesis demo (DP=2×TP=2 with SIGKILL).

## Adapting for a different cluster

1. **Partition name**: replace `scavenge`, `scavenge_gpu`, `gpu`,
   `gpu_devel` with whatever partitions the target cluster has. The
   `--partition=` directive is the only place this matters.
2. **GPU constraint**: replace `--constraint="..."` with the target
   cluster's feature names. Yale uses `v100|a5000|a100|rtx3090|...`;
   most clusters either use the same Slurm feature names or a different
   convention (e.g. `gpu_h100`). Check with `sinfo -o "%n %f"`.
3. **NCCL settings**: the exclusion-style `NCCL_SOCKET_IFNAME` works
   on Yale Grace. On clusters with InfiniBand, drop
   `NCCL_IB_DISABLE=1` and set `NCCL_NET_GDR_LEVEL=PIX` (or appropriate).
4. **Bad-node exclude list**: `--exclude=r805u36n01,r805u38n01` is
   Yale-specific. Remove or update for your cluster.
5. **Venv**: if the target cluster has a different CUDA driver, build
   a side venv with the matching torch wheel:
   - cu126 (12.6 driver): `pip install torch==2.11.0+cu126 --index-url https://download.pytorch.org/whl/cu126`
   - cu118 (older drivers, 11.8): `pip install torch==2.4.1+cu118 --index-url https://download.pytorch.org/whl/cu118`

## Result directory structure

Each run writes:
```
runs/<group>/<job_id>/
  summary.json                 # losses, parallelism, fluidft metadata
  env.json                     # full environment captured
  nvidia-smi.txt               # GPU snapshot
  control_store.json           # coordinator events (if coord enabled)
  coordinator.log              # coord server log
  external_injector.jsonl      # injected fault events (if fault enabled)
  checkpoints/
    step_4/                    # DCP committed checkpoint
    step_8/
    registry.json
```

Aggregate results across all runs:
```bash
python scripts/aggregate_handoff_results.py --root .
# Writes runs/HANDOFF_VALIDATION_RUNS.md with the cross-cluster table.
```

## Currently queued at Yale (as of 2026-04-30 09:25)

Submitted but pending due to fairshare/priority pressure on Yale Grace's
scavenge_gpu and scavenge partitions. Re-submitting these on another
cluster would jump the queue:

| Script | Job IDs | Reason |
|---|---|---|
| qwen_v100_16gpu.sbatch | 57875610 | 14h queue wait |
| qwen_v100_8gpu.sbatch | 57875975 | 15h queue wait |
| qwen_a5000_4gpu.sbatch | 57876602–04 | 9h queue wait |
| qwen_gpu_8gpu.sbatch | 57876009 | 11h queue wait |
| qwen_rtx2080ti_2gpu.sbatch | 57876599–601 | 15h queue wait |
| qwen_scavenge_wide_*.sbatch | 57876736–46 | unscheduled |

## Validating a successful run

A green run produces a `summary.json` with:
- non-empty `losses` array
- `losses[0] > losses[-1]` (loss decreases — real training)
- `fluidft.shard_maps.tp.num_shards > 0` (FluidFT registered the regions)
- `parallelism.dp == NPROC_PER_NODE / TP_SIZE`
- For DCP runs: `checkpoints` array contains `status: "committed"` entries

For fault-injection runs, additionally:
- `external_injector.jsonl` contains `kind: "sigkill_sent"`
- `control_store.json` `jobs.<id>.events` contains the fault event

## Cross-reference

- `runs/HANDOFF_VALIDATION.md` — top-level validation report
- `runs/HANDOFF_VALIDATION_RUNS.md` — auto-aggregated table of all runs
- `runs/handoff_validation/summary.json` — simulator headline numbers
- `runs/scale_simulation/` — §17.13 scale-simulation tables
