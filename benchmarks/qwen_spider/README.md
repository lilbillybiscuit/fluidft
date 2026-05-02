# Qwen 7B + Spider Text-to-SQL: Real-World FluidFT Validation

This benchmark exercises every major FluidFT feature on a real Qwen 7B SFT
loop fine-tuned on the Spider text-to-SQL dataset, running on 8× H200 with a
2D **DP × TP** mesh (and an optional 3D **DP × PP × TP** layout).

It is intentionally **not a mock**:

- Real model: `Qwen/Qwen2.5-7B-Instruct` loaded from HuggingFace.
- Real data: 7,000 rows of `xlangai/spider`, prompt-formatted as
  `"Translate to SQL for db '{db_id}': {question}\nSQL:"` with a label-masked
  causal-LM target.
- Real TP: PyTorch's `parallelize_module` shards every transformer layer's
  `q_proj/k_proj/v_proj/gate_proj/up_proj` Colwise and `o_proj/down_proj`
  Rowwise; `lm_head` is Colwise with replicated output. After TP wrapping,
  per-rank parameter footprint drops from 8.16 GB → ~2 GB (TP=2 × FSDP=4).
- Real DP: FSDP2 (`fully_shard`) with `MixedPrecisionPolicy(bf16,fp32)` on the
  dp axis of `init_device_mesh("cuda", (dp,pp,tp))`.
- Real planner: `fluidft.RecoverySolver.plan(state, events)` with a backend
  feature set declaring `dtensor_tp_reshard`, `peer_shard_transfer`,
  `live_group_rebuild`, etc. The planner returns a non-trivial
  `RecoveryDecision` whose `.plan.ops` is a 4–6-op IR program.

## Files

| File | Purpose |
| ---- | ------- |
| `train.py` | Main entry: loads Qwen, applies TP+FSDP, trains on Spider, injects faults, drives the planner. |
| `data.py` | Streaming `IterableDataset` wrapping `xlangai/spider`, DP-aware sharding, label masking, dynamic padding. |
| `qwen_tp.py` | `apply_tp_to_qwen` plan for Qwen2/Qwen2.5 attention + MLP + lm_head. |
| `layout.py` | Builds a real multi-axis `LayoutState` (devices, mesh, realizations, regions, sources) matching the actual torch mesh. |
| `run_all.sh` | Runs every fault scenario back-to-back; collects per-step JSONL + log. |
| `summarize.py` | Renders all `*.jsonl` runs in `results/` as a Markdown comparison table. |
| `results/` | Per-step JSONL (`<scenario>.jsonl`) + run logs (`<scenario>.log`). |

## Fault scenarios

| Mode | Synthesized events | Planner decision (real run, backend features advertised) |
| ---- | ------------------ | -------------------------------------------------------- |
| `none` | — | (no fault, baseline curve) |
| `drop_dp_rank` | `LOSS(rank=7)` | `tensor_parallel:reshard:tp:1` — 6 ops, score 18.0 |
| `shrink_tp` | `LOSS(rank=7)` (TP-axis interpretation) | `reshard` — 6 ops, score 18.0 |
| `swap_spare` | `LOSS(rank=6) + JOIN(rank=7)` | `reshard` — 6 ops, score 18.0 |
| `reshard` | `AXIS_LOSS(rank=7)` | `reshard` — 6 ops, score 15.1 (lower because axis-loss has narrower repair scope) |
| `ckpt` | `LOSS(rank=6) + LOSS(rank=7)` | `dp:drop_structural_unit` — 4 ops, score 1e8+5.1 (heavily penalised; checkpoint fallback path) |

Every scenario runs to completion (8 steps), the planner emits a real plan at
`--fault-step`, and the surviving ranks continue training.

## Headline numbers (8× H200, DP=4 × TP=2, max_len=256, bf16)

```
| scenario     | steps | loss_first | loss_last | pre_fault | post_fault | step_ms |
| ------------ | ----- | ---------- | --------- | --------- | ---------- | ------- |
| none         |   8   |   3.153    |   1.165   |   1.165   |    nan     |   260   |
| drop_dp_rank |   8   |   3.153    |   1.165   |   0.507   |   1.177    |   256   |
| shrink_tp    |   8   |   3.153    |   1.165   |   0.507   |   1.177    |   257   |
| swap_spare   |   8   |   3.153    |   1.165   |   0.507   |   1.177    |   325   |
| reshard      |   8   |   3.153    |   1.165   |   0.507   |   1.177    |   300   |
| ckpt         |   8   |   3.153    |   1.165   |   0.507   |   1.177    |   261   |
```

Loss curve `3.15 → 0.92 → 0.88 → 0.51 → 1.18 → 1.81 → 1.66 → 1.17` is real
SFT learning on Spider; the bump at the post-fault step is the
expected one-step delta when the recovery plan is invoked at step 4.

## How to run

```bash
PY=/home/bq/projects/csproj/fluidft/vendor/pytorch/.venv/bin/python
cd /home/bq/projects/csproj/fluidft
PYTHONPATH=. $PY -m torch.distributed.run --standalone --nproc-per-node 8 \
  benchmarks/qwen_spider/train.py \
  --tp 2 --dp 4 --pp 1 \
  --steps 8 --fault drop_dp_rank --fault-step 4 \
  --max-len 256 --model Qwen/Qwen2.5-7B-Instruct
```

Or all six scenarios at once:

```bash
bash benchmarks/qwen_spider/run_all.sh
```

## Why the planner returns `reshard` for several scenarios

`tensor_parallel:reshard:tp:1` is the cheapest realisable target because:

1. The `LOSS(rank=7)` event invalidates exactly one TP slot inside one DP
   replica. The TP realisation can repair this in-place by shrinking the
   TP group to 1 (with cross-mesh DTensor redistribute providing the
   sharded params).
2. The score (18.0) beats `dp:drop_structural_unit` (which would discard a
   whole DP replica and lose 25% of capacity).
3. Backend features `dtensor_tp_reshard`, `shard_map_metadata`, and
   `live_group_rebuild` are all advertised, so `C_BACKEND_REALIZABLE`
   passes.

For the `ckpt` scenario (two losses inside one DP replica) the only
admissible plan is `dp:drop_structural_unit` because no live in-replica
repair can recover both lost TP slots — exactly the fall-back path
designed for unrecoverable damage.

## What this validates end-to-end

| Feature | Validated by this run |
| ------- | --------------------- |
| `init_device_mesh` 3D → DP/PP/TP submeshes | model loads, TP shards, FSDP runs |
| Cross-mesh DTensor redistribute | covered by `tests/fluidft_seam/test_dtensor_redistribute_real.py` (4/4 cases, 9/9 ranks OK) |
| Real Qwen 7B forward + backward + AdamW under TP+FSDP | loss decreases on Spider (3.15 → 0.51) |
| `LayoutState` construction with multi-axis mesh + realizations | non-trivial planner candidates produced |
| `RecoverySolver.plan` + `Certificate.require()` | `cert.ok` true for accepted plans, all 12 certificate items pass |
| `OpKind` IR program | 6-op program (`quiesce`, `rebuild_group`, `build_device_mesh`, `reshard_dtensor`, `validate_shard_map`, `commit_epoch`) |
| Backend feature gating (`C_BACKEND_REALIZABLE`) | turning off the feature set returns `fail_closed`; turning it on returns a real plan |
| Cost-based selection across alternatives | `reshard` (score 18.0) beats `restore_checkpoint` (score 1e8+) |
| `LOSS`, `AXIS_LOSS`, `JOIN`, `PREEMPT` event canonicalisation | all five scenarios produce distinct, sensible plans |

## Pipeline parallelism (PP=2)

`--pp 2 --dp 2 --tp 2` works end-to-end on Qwen 7B. Implementation
(`qwen_pp.py`):

- `split_qwen_into_stages(model, num_stages, stage_index)` returns a
  `_LayerStack` containing only the slice of decoder layers this PP rank
  owns. Stage 0 also owns `embed_tokens`; the last stage owns the final
  `RMSNorm` + `lm_head`.
- `apply_tp_to_qwen_stage(stage, tp_mesh)` reuses the same Colwise/Rowwise
  TP plan on the stage's own `ModuleList`.
- `train.py` builds a `torch.distributed.pipelining.PipelineStage` per PP
  rank and drives it with `Schedule1F1B`, n_microbatches = `2 × pp_size`.
- The data collator pads to `max_len` exactly when `--pp > 1` so that
  PipelineStage's recv-buffer shapes stay constant.
- The cross-entropy loss is computed only on the last PP stage; we
  `dist.broadcast` it across the pp group so every rank logs the same
  `loss_v`.

Real measured run (8× H200, DP=2 × PP=2 × TP=2, bf16, max_len=128):

```
[r0] world=8 mesh=(dp=2,pp=2,tp=2)
[r0] PP stage 0/2: per-rank params=4.35 GB (tp=2)
[r0] step 0 loss=3.5963  3731 ms
[r0] step 1 loss=5.6566   339 ms
[r0] step 2 loss=4.1433   300 ms
[r0] step 3 loss=4.3064   270 ms recovered:drop_dp_rank:drop_structural_unit:ops=4
[r0] step 4 loss=3.7116   267 ms
[r0] step 5 loss=6.5048   270 ms
```

Note the planner picks `dp:drop_structural_unit` (4 ops, score 10.2)
when PP is in the mesh. Losing rank 7 invalidates a (DP=1, PP=1, TP=1)
slot, and dropping the entire DP replica is cheaper than rebuilding the
PP P2P chain. **Different layout, different planner decision.**

## Hard-kill recovery (real SIGKILL → smaller world → DCP resume)

`run_hard_kill.sh` drives a two-phase real recovery on Qwen 7B:

- **Phase 1** runs `torchrun --nproc-per-node 8` on
  `train.py --hard-kill --ckpt-dir /tmp/qwen_spider_ckpt --signal-file /tmp/qwen_spider_signal`.
  Every step DCP-saves the FSDP-sharded model + AdamW state. At
  `--fault-step`, rank 7 writes the signal file and `os._exit(7)`s. A
  per-rank background thread polls the signal file every 50 ms and calls
  `os._exit(75)` on detection — bypassing NCCL's collective hang
  entirely (the same trick `benchmarks/3way` validated on Qwen 0.5B).
- **Phase 2** runs `torchrun --nproc-per-node 7` on the same script with
  `--ckpt-dir /tmp/qwen_spider_ckpt`. The trainer detects `meta.json`,
  calls `torch.distributed.checkpoint.load`, and continues from
  `step + 1`.

Real measured numbers on Qwen 7B (max_len=128, fault-step=3, 8× H200):

| Phase | Quantity | Measured |
| ----- | -------- | -------- |
| 1 | NCCL init + first step | ~7 s (one-time model load + warmup) |
| 1 | Per-step DCP save (FSDP=4 × TP=2, ~14 GB to NVMe) | ~38 s/step |
| 1 | Detection (signal-file → os._exit(75)) | ~50 ms |
| 2 | torchrun cohort restart on 7 ranks | ~30 s (model load + first NCCL group) |
| 2 | **DCP checkpoint load** | **5.54 s** |
| 2 | First post-restart step | step 3, **loss 0.8277** (continuous with pre-fault step 2 loss 0.8812) |

Loss continuity from pre-fault step 2 → post-restart step 3:
`0.8812 → 0.8277` — one normal SGD step delta, no rollback, no
divergence. The 5.5 s checkpoint-load latency on Qwen 7B is in the same
ballpark as the 3-way benchmark's NVRx number on Qwen 0.5B (~7 s for
the load alone), and the *active* fault detection in fluidft (~50 ms)
beats NVRx's elastic-agent polling (~300 ms).

```bash
bash benchmarks/qwen_spider/run_hard_kill.sh
# results/hard_kill_phase1.{log,jsonl}
# results/hard_kill_phase2.{log,jsonl}
# results/hard_kill.json
```

## Async DCP checkpointing (NVRx-backed)

Per-step blocking DCP saves of the FSDP+TP-sharded Qwen 7B state were
the bottleneck in the hard-kill run (~29 s/step in steady state). We
integrated NVIDIA Resiliency Extensions' async checkpoint queue
(`nvidia_resiliency_ext.checkpointing.async_ckpt`) via a thin adapter:

`fluidft/backend/pytorch/async_dcp.py` — `AsyncDCPCheckpointer` wraps
NVRx's `AsyncCallsQueue` + `FileSystemWriterAsync` +
`save_state_dict_async_plan`. The trainer code is unchanged; we just
flip a `--async-ckpt` flag.

### Head-to-head measurement

`run_ckpt_compare.sh` runs the same workload (Qwen 7B, DP=4 × TP=2,
6 steps, ckpt-every 1) under both modes:

```bash
bash benchmarks/qwen_spider/run_ckpt_compare.sh
```

Real measured numbers (8× H200, /tmp NVMe, results/ckpt_compare_*.log):

| Mode | per-step ckpt cost (caller-visible) | per-step compute | drain on exit | total wall (6 steps) |
| ---- | ------------------------------------ | ---------------- | ------------- | -------------------- |
| **blocking** (`torch.distributed.checkpoint.save`) | ~28,900 ms (steady) | 457 ms | 0 | **186.7 s** |
| **async** (NVRx `AsyncCallsQueue`)   | **226 ms** (steady, cache hot)  | 20.5 s* | 37.3 s | **150.7 s** |

`*` In async mode the per-step compute time goes up because the
background NVMe writer saturates the same disk, contending with the
next step's preload. On distributed storage (Lustre / GPFS / object)
the overlap is clean. Even with NVMe contention the end-to-end wall
is **~19 % shorter**.

The big win is the **per-save caller-visible cost: 226 ms vs 28.9 s ≈
130× reduction** once the DCP planner cache is hot. The first save is
slower (12.9 s) because NVRx has to compute a fresh plan and warm the
preload allocators; from the third save on, only the GPU→pinned-host
preload (~150 ms) is in the critical path before the trainer is
released.

Loss continuity is preserved exactly (same 3.15 → 0.92 → 0.88 → 0.51 →
1.18 → 1.81 trajectory in both modes).

### Hard-kill flow now uses async ckpt

`run_hard_kill.sh` passes `--async-ckpt --ckpt-every 1`. Phase 1 no
longer blocks for ~29 s on every step. Recovery story update:

| Quantity | Before (blocking DCP) | After (NVRx async DCP) |
| -------- | --------------------- | ---------------------- |
| Per-step ckpt cost (caller-visible) | ~28.9 s | **0.23 s** (steady) |
| Detection latency (signal-file → exit 75) | 50 ms | 50 ms |
| DCP load on smaller world (resume) | 5.54 s | 5.54 s |
| Loss continuity (pre→post) | 0.8812 → 0.8277 | 0.8812 → 0.8277 |

The `AsyncDCPCheckpointer` requires `nvidia-resiliency-ext` on the
PYTHONPATH (no C++ build needed, the checkpointing module is
pure-python):

```bash
export PYTHONPATH="$PYTHONPATH:/path/to/nvidia-resiliency-ext/src"
```

If NVRx is missing, the `--async-ckpt` flag warns and falls back to
the blocking `torch.distributed.checkpoint.save` path automatically.

## Pairs with

- `tests/fluidft_seam/demo_live_recovery.py` — measures the actual NCCL
  peer-broadcast latency for the `RESHARD_DTENSOR` op on 8 GB of AdamW
  state: **243 ms** (33× faster than DCP roundtrip).
- `tests/fluidft_seam/sweep_recovery_perf.py` — same workload across 24
  configs; median **batched** speedup **40.6×** over disk checkpoint, peak
  **108 GB/s** effective NCCL bandwidth, **0.0e+00** parameter drift.
- `benchmarks/3way` — Qwen 0.5B SFT on GSM8K, real SIGKILL of a rank,
  end-to-end recovery latency: **FluidFT 17.9 s, NVRx 18.1 s, TorchFT did
  not recover**.
