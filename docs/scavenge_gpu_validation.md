# scavenge_gpu FluidFT validation

This validation path is batch-only and scoped to the `scavenge_gpu` partition.
It writes artifacts under:

```text
runs/fluidft/scavenge_gpu/$SLURM_JOB_ID/
```

Each run directory contains:

- `env.json`: complete Slurm and runtime environment captured at job start.
- `nvidia-smi.txt`: GPU inventory and current `nvidia-smi` output when available.
- `scavenge_gpu_scan.json`: parsed `scontrol -o show node` availability snapshot.
- `events/rank_*.jsonl`: local FluidFT validation events from each rank.
- `control_store.json`: runtime coordinator state.
- `events_summary.json`, `control_summary.json`, `summary.json`: compact summaries.

## Check availability without submitting a job

```bash
cd /gpfs/gibbs/pi/gerstein/bnq3/csproj_gibbs/fluidft
python3 scripts/scan_scavenge_gpu.py
python3 scripts/scan_scavenge_gpu.py --json > /tmp/scavenge_gpu_scan.json
```

The scanner only uses `scontrol -o show node`. It filters to nodes in
`scavenge_gpu`, rejects non-empty reservations, rejects bad state tokens such
as `maint`, `resv`, `reserved`, `drain`, and `planned`, then reports
schedulable free GPUs by model from `Gres`, `AllocTRES`, and idle CPU evidence
when Slurm exposes `CPUTot`/`CPUAlloc`. Nodes with free GPU GRES but zero idle
CPUs are accepted into the raw node table but not counted as eligible.

## Submit smoke mode

Smoke mode requests one GPU on one `scavenge_gpu` node, records `nvidia-smi`,
starts the FluidFT coordinator, and runs a one-rank synthetic training loop.

```bash
cd /gpfs/gibbs/pi/gerstein/bnq3/csproj_gibbs/fluidft
sbatch --export=ALL,MODE=smoke,STEPS=4 jobs/run_fluidft_scavenge_gpu.sbatch
```

The wrapper also accepts the mode as a positional argument:

```bash
sbatch jobs/run_fluidft_scavenge_gpu.sbatch smoke
```

## Submit DDP mode

DDP mode runs a tiny synthetic DDP workload through `torch.distributed.run`.
For a one-node two-GPU check:

```bash
cd /gpfs/gibbs/pi/gerstein/bnq3/csproj_gibbs/fluidft
sbatch --nodes=1 --gres=gpu:2 --export=ALL,MODE=ddp,NPROC_PER_NODE=2,STEPS=8 jobs/run_fluidft_scavenge_gpu.sbatch
```

For a two-node run with one rank per GPU on each node, adjust the resource
request and `NPROC_PER_NODE` together:

```bash
cd /gpfs/gibbs/pi/gerstein/bnq3/csproj_gibbs/fluidft
sbatch --nodes=2 --gres=gpu:2 --export=ALL,MODE=ddp,NPROC_PER_NODE=2,STEPS=8 jobs/run_fluidft_scavenge_gpu.sbatch
```

Do not use `salloc` for this validation path; `scavenge_gpu` should be driven
through `sbatch`.
