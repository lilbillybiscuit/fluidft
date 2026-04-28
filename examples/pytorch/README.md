# PyTorch demos (new paradigm)

Each demo uses the layered API in the order the grammar defines the calculus:

- **Layer 1 — Placement Algebra**: `fluidft.compute.*`, `state_from_module()`.
- **Layer 2 — Observation**: `fluidft.observe.*`, `Session`, events.
- **Layer 3 — Transition Grammar**: `planner.plan(state, event)`.
- **Layer 4 — Execution Backend**: `PyTorchBackend` — realises plans over `torch.distributed` + NCCL.

Common ingredients across all demos:

```python
import fluidft as flft
from fluidft.backend.torch import PyTorchBackend, state_from_module

mesh  = flft.init_typed_mesh(...)
state = state_from_module(model, mesh, optimizer=opt)   # L1
backend = PyTorchBackend(active_pg=dist.group.WORLD)    # L4
session = flft.Session(state=state, backend=backend)
```

| # | File | Scenario | Transition | Measured recovery |
|---|---|---|---|---|
| 01 | `01_dp_drop.py` | TinyMLP, DP=8 → 7, rank killed | `DropUnit` | ~40–90 ms |
| 02 | `02_dp_grow.py` | TinyMLP, DP=3 → 4, spare joins | `Grow` | ~100 ms |
| 03 | `03_rl_boundaries.py` | Nested rollout / reward / training boundaries | — (pattern demo) | — |
| 04 | `04_real_llm_dp_drop.py` | Qwen2.5-0.5B (290 tensors), DP=8 → 7, synthetic batch | `DropUnit` | ~87 ms (p95) |
| 05 | `05_qwen_finetune_gsm8k.py` | Qwen2.5-0.5B SFT on GSM8K, DP=8 → 7, real loss 1.97 → 0.0006 | `DropUnit` | ~122 ms |
| 06 | `06_qwen_cascade_8_to_4.py` | Qwen2.5-0.5B SFT, four sequential DropUnits: DP=8→7→6→5→4, loss 2.05 → 0.0004 | `DropUnit` × 4 | 88 → 80 → 64 → 59 ms |
| 07 | `07_qwen_session_driven.py` | **Same scenario as 05, but fault handling is `session.deliver(event)` — one line** | `DropUnit` | **87.7 ms** |
| 08 | `08_qwen_baseline.py` | Qwen2.5-0.5B SFT on GSM8K, no fault tolerance | none | comparison baseline |
| 09 | `09_qwen_nvrx.py` | Same workload with NVRx-style heartbeat + restart checkpoints | checkpoint restart | comparison scaffold |
| 10 | `10_qwen_torchft.py` | Same workload with TorchFT Manager/DDP/Optimizer | TorchFT quorum recovery | comparison scaffold |
| 11 | `11_qwen_fluidft.py` | Same workload with FluidFT Session/PyTorchBackend | `DropUnit` | comparison scaffold |

## Running

GPU nodes:

```bash
torchrun --nproc-per-node=8 examples/pytorch/01_dp_drop.py
```

Or self-spawning (uses `torch.multiprocessing`):

```bash
python examples/pytorch/01_dp_drop.py
```

`03_rl_boundaries.py` is a single-process CPU demo:

```bash
python examples/pytorch/03_rl_boundaries.py
```

The Qwen comparison scripts share `qwen_sft_common.py` and keep the wrapper
logic separate:

```bash
torchrun --standalone --nproc-per-node=2 examples/pytorch/08_qwen_baseline.py

ft_launcher --standalone --nnodes=1 --nproc-per-node=2 --max-restarts=3 \
  examples/pytorch/09_qwen_nvrx.py --inject-fault-step 5 --fault-rank 1

torchft_lighthouse --bind 127.0.0.1:29510 --min_replicas 1
TORCHFT_LIGHTHOUSE=http://127.0.0.1:29510 torchrun --standalone --nproc-per-node=2 \
  examples/pytorch/10_qwen_torchft.py --inject-fault-step 5 --fault-rank 1

torchrun --standalone --nproc-per-node=2 examples/pytorch/11_qwen_fluidft.py \
  --inject-fault-step 5 --fault-rank 1
```

## What is *not* in this directory

- Multi-fault sequences, long runs with TB logging, the full elastic launcher, the
  TP/PP demos on real GPUs — see `../_deprecated/` for the original
  hand-plumbed versions. Those are the empirical evidence for the thesis.
  They still run; they just predate the Backend ABC and the
  `state_from_module` helper.

- Benchmarks and cross-framework comparisons — still at the top level
  (`../compare_all_frameworks.py`, `../recovery_bench.py`, etc.).

## Relation to the JAX demos

`../jax/` mirrors this directory for the JAX POC. Layer 1 and Layer 2
imports are identical because they are framework-neutral; only the
backend swaps (`PyTorchBackend` ↔ `JaxBackend`), and the state builder
swaps (`state_from_module` ↔ `state_from_params`). That's the paradigm
paying rent.
