# fluidft — portable bundle

This bundle contains everything needed to reproduce the fluidft benchmarks
(`3way` framework comparison and `peer_recovery` checkpointless reshard)
on a fresh machine.

Box requirements:
- Linux x86_64
- Python 3.12 (or 3.11)
- CUDA driver compatible with **CUDA 12.6** (run `nvidia-smi` to check)
- 1+ NVIDIA GPU (8 GPUs for the full 3-way bench; 2 GPUs for the peer-recovery demo)
- ~30 GB free disk for the venv + Qwen 0.5B weights cache

## 1. Install dependencies

```bash
tar xf fluidft_portable.tar.gz
cd fluidft_portable
bash setup.sh
```

`setup.sh` creates a venv at `./venv/` and pip-installs the exact versions
used in the bench (PyTorch 2.11.0+cu126 from the upstream wheel index, plus
transformers / nvidia-resiliency-ext / torchft / matplotlib).

## 2. Activate the venv

```bash
source ./venv/bin/activate
export PYTHONPATH="$PWD:$PYTHONPATH"
```

## 3. Quick smoke check

```bash
python -m pytest tests/fluidft/unit -x -q          # 48 unit tests
python -m pytest tests/fluidft/integration -x -q    # 6 integration tests
```

All 71 tests should pass.

## 4. Run the peer-recovery demo (2 GPUs, ~3 min)

```bash
python benchmarks/peer_recovery/orchestrate.py \
  --warmup-steps 4 --cont-steps 4 \
  --kill-after-min-s 12 --kill-after-max-s 18

# Render charts
LATEST=$(ls -td runs/peer_recovery/*/ | head -1)
python benchmarks/peer_recovery/make_charts.py --run-dir "$LATEST"
python benchmarks/peer_recovery/make_diagrams.py --run-dir "$LATEST"

ls "$LATEST/charts/"
```

Expected: 8 PNGs covering the loss curve, recovery timeline, method
comparison, state transferred, sequence diagram, data-flow, state machine.

## 5. Run the full 3-way bench (8 GPUs, ~10 min)

```bash
python benchmarks/3way/orchestrate.py \
  --frameworks fluidft,torchft,nvrx \
  --steps 24 \
  --kill-after-min-s 8 --kill-after-max-s 16 \
  --timeout-s 360

# Render charts
LATEST=$(ls -td runs/bench_3way/*/ | head -1)
python benchmarks/3way/make_charts.py --run-dir "$LATEST"
```

Expected:
- fluidft and nvrx finish all 24 steps with ~17–18 s recovery latency
- torchft will likely stall at quorum (known issue, see `benchmarks/3way/RESULTS.md`)

## 6. GSM8K data

`data/gsm8k/train.parquet` and `test.parquet` are bundled. They're the same
parquet files used during development; the trainers reference them by
absolute path `/workspace/csproj/rltest/data/gsm8k/train.parquet`. On a
fresh machine, override with `--data-parquet $PWD/data/gsm8k/train.parquet`.

## 7. Where things live

```
fluidft_portable/
├── setup.sh                            # one-shot pip install
├── PORTABLE_README.md                  # this file
├── pyproject.toml                      # fluidft package metadata
├── fluidft/                            # main package
├── benchmarks/
│   ├── 3way/                           # 3-way bench (orchestrator + 3 trainers + supervisor + killer + charts)
│   │   └── RESULTS.md                  # full write-up of the 3-way comparison
│   └── peer_recovery/                  # checkpointless reshard demo (2 GPUs)
├── examples/
│   └── qwen_1_5b/                      # Qwen 0.5B/1.5B SFT example with TP/DP/recovery wiring
├── tests/                              # 71 unit + integration tests
├── jobs/                               # Slurm + bash launcher scripts
├── data/
│   └── gsm8k/                          # train.parquet, test.parquet
└── liverecovery.md                     # the design spec we implemented
```

## 8. Known issues

- The Qwen 1.5B example expects `Qwen/Qwen2.5-0.5B-Instruct` or similar via
  HuggingFace Hub. First run will download ~1 GB.
- TorchFT 0.1.1's lighthouse quorum stalls when 8 replicas share one host.
- For TP > 2 with Qwen 0.5B, the model's 14 attention heads don't divide
  cleanly. Use Qwen 1.5B (12 heads → TP ∈ {1,2,3,4,6,12}) for those layouts.
