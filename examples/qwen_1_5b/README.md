# Qwen 1.5B Fluid-RLC Training Example

This example runs a small supervised fine-tuning loop for
`Qwen/Qwen2.5-1.5B-Instruct` through the Fluid-RLC PyTorch path.

It is intentionally an example run, not a benchmark harness:

- default model: `Qwen/Qwen2.5-1.5B-Instruct`
- default data: a tiny synthetic instruction set generated locally
- default training shape: one GPU, batch size 1, short context, checkpoint every
  few steps
- optional DDP: launch with `torchrun` or the provided Slurm script by setting
  `NPROC_PER_NODE`

## Local Smoke Command

Use `--help` for a dependency-free parser check:

```bash
python examples/qwen_1_5b/train.py --help
```

For a smaller GPU smoke, override the model to the repo's existing 0.5B Qwen
shape:

```bash
sbatch --export=ALL,MODEL_NAME=Qwen/Qwen2.5-0.5B-Instruct,STEPS=1,CHECKPOINT_EVERY=1000 jobs/run_qwen_1_5b_fluid_rlc.sbatch
```

Direct CPU execution works only if the selected model is already available and
small enough for the host:

```bash
python examples/qwen_1_5b/train.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --steps 1 \
  --checkpoint-every 1000 \
  --output-dir runs/qwen_1_5b/local-smoke
```

## scavenge_gpu Command

Submit the default one-GPU Qwen 1.5B example:

```bash
sbatch jobs/run_qwen_1_5b_fluid_rlc.sbatch
```

Run a two-GPU DDP variant inside one node:

```bash
sbatch --gres=gpu:2 --export=ALL,NPROC_PER_NODE=2 jobs/run_qwen_1_5b_fluid_rlc.sbatch
```

Common overrides:

```bash
sbatch --export=ALL,STEPS=20,MAX_LEN=512,MODEL_NAME=Qwen/Qwen2.5-1.5B-Instruct jobs/run_qwen_1_5b_fluid_rlc.sbatch
```

Artifacts are written to `runs/qwen_1_5b/<slurm-job-id>/`, including the
training summary, Fluid checkpoint registry, optional coordinator state, and
Slurm stdout/stderr under `jobs/logs/`.
