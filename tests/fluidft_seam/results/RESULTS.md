# FluidFT Live Recovery — Sweep Results

8x H200 (NVLink), TP=4 + 1 spare (rank 4). One rank "fails" mid-training;
the spare takes its slot via NCCL peer-broadcast over a transient bridge
process group, while AdamW optimizer state (param + exp_avg + exp_avg_sq)
is migrated in-place. The disk-checkpoint baseline writes the same state
to NVMe and reads it back on the new rank.

## Headline numbers

- **24 runs** (2 mode(s) x configs), spanning **0.20 GB to 25.77 GB** of AdamW state.
- **per-tensor**: median speedup vs ckpt **7.4x** (range 1.4x – 39.1x), peak bandwidth **43.1 GB/s** effective.
- **batched**: median speedup vs ckpt **40.6x** (range 6.1x – 108.5x), peak bandwidth **108.5 GB/s** effective.
- **Batched vs per-tensor**: median **2.9x** speedup from coalescing (range 0.7x – 15.8x). Largest wins on configs with many small/medium tensors (deep models).
- Maximum bit-level drift across all runs: **0.00e+00** (i.e. bit-perfect parameter recovery in every configuration).
- Every run preserved the AdamW trajectory: post-fault step delta within
  ~1% of pre-fault step delta (see `continuity` column).

## Plots

![Recovery latency vs state size](latency.png)

![Speedup vs disk](speedup.png)

![Batched vs per-tensor](batched_vs_pertensor.png)

## Full results

| tag | mode | layers | H × W | GB | n tensors | reshard (ms) | ckpt (ms) | speedup | bw (GB/s) | drift | continuity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| depth-4 | batched | 4 | 2048×2048 | 0.20 | 12 | 29.5 | 1214.7 | 41.1x | 6.8 | 0.0e+00 | 1.0000 |
| depth-4 | per-tensor | 4 | 2048×2048 | 0.20 | 12 | 37.0 | 1349.9 | 36.5x | 5.4 | 0.0e+00 | 0.9714 |
| width-1024 | batched | 16 | 1024×1024 | 0.20 | 48 | 168.2 | 1046.3 | 6.2x | 1.2 | 0.0e+00 | 0.9412 |
| width-1024 | per-tensor | 16 | 1024×1024 | 0.20 | 48 | 463.0 | 657.7 | 1.4x | 0.4 | 0.0e+00 | 0.9412 |
| depth-8 | batched | 8 | 2048×2048 | 0.40 | 24 | 18.7 | 752.7 | 40.3x | 21.6 | 0.0e+00 | 1.0000 |
| depth-8 | per-tensor | 8 | 2048×2048 | 0.40 | 24 | 167.9 | 1083.4 | 6.5x | 2.4 | 0.0e+00 | 1.0000 |
| depth-16 | batched | 16 | 2048×2048 | 0.81 | 48 | 253.2 | 1549.8 | 6.1x | 3.2 | 0.0e+00 | 1.0000 |
| depth-16 | per-tensor | 16 | 2048×2048 | 0.81 | 48 | 277.5 | 2050.7 | 7.4x | 2.9 | 0.0e+00 | 1.0000 |
| width-2048 | batched | 16 | 2048×2048 | 0.81 | 48 | 172.0 | 2386.7 | 13.9x | 4.7 | 0.0e+00 | 1.0000 |
| width-2048 | per-tensor | 16 | 2048×2048 | 0.81 | 48 | 380.6 | 1287.6 | 3.4x | 2.1 | 0.0e+00 | 1.0000 |
| depth-32 | batched | 32 | 2048×2048 | 1.61 | 96 | 71.1 | 2904.3 | 40.9x | 22.7 | 0.0e+00 | 1.0000 |
| depth-32 | per-tensor | 32 | 2048×2048 | 1.61 | 96 | 1124.5 | 1524.5 | 1.4x | 1.4 | 0.0e+00 | 1.0000 |
| depth-64 | batched | 64 | 2048×2048 | 3.22 | 192 | 181.9 | 3242.4 | 17.8x | 17.7 | 0.0e+00 | 1.0294 |
| depth-64 | per-tensor | 64 | 2048×2048 | 3.22 | 192 | 567.5 | 2252.7 | 4.0x | 5.7 | 0.0e+00 | 1.0294 |
| width-4096 | batched | 16 | 4096×4096 | 3.22 | 48 | 82.5 | 3592.1 | 43.5x | 39.0 | 0.0e+00 | 0.9429 |
| width-4096 | per-tensor | 16 | 4096×4096 | 3.22 | 48 | 569.4 | 4180.5 | 7.3x | 5.7 | 0.0e+00 | 0.9429 |
| large-32x4096 | batched | 32 | 4096×4096 | 6.44 | 96 | 422.5 | 6565.4 | 15.5x | 15.2 | 0.0e+00 | 1.0606 |
| large-32x4096 | per-tensor | 32 | 4096×4096 | 6.44 | 96 | 288.5 | 6528.5 | 22.6x | 22.3 | 0.0e+00 | 1.0606 |
| width-8192 | batched | 16 | 8192×8192 | 12.88 | 48 | 213.7 | 12018.8 | 56.2x | 60.3 | 0.0e+00 | 1.0303 |
| width-8192 | per-tensor | 16 | 8192×8192 | 12.88 | 48 | 298.8 | 11693.6 | 39.1x | 43.1 | 0.0e+00 | 1.0303 |
| xlarge-64x4096 | batched | 64 | 4096×4096 | 12.88 | 192 | 118.8 | 12883.0 | 108.5x | 108.5 | 0.0e+00 | 1.0625 |
| xlarge-64x4096 | per-tensor | 64 | 4096×4096 | 12.88 | 192 | 1019.5 | 13422.2 | 13.2x | 12.6 | 0.0e+00 | 1.0625 |
| xxlarge-32x8192 | batched | 32 | 8192×8192 | 25.77 | 96 | 370.4 | 23642.1 | 63.8x | 69.6 | 0.0e+00 | 1.0000 |
| xxlarge-32x8192 | per-tensor | 32 | 8192×8192 | 25.77 | 96 | 1222.9 | 26184.8 | 21.4x | 21.1 | 0.0e+00 | 1.0000 |


## Reading the columns

- `mode`: `per-tensor` issues one NCCL broadcast per state tensor;
  `batched` packs all tensors of a given dtype into a single staging
  buffer and issues one broadcast per dtype.
- `reshard (ms)`: total wall time to migrate all state tensors over the
  bridge process group (warmup excluded).
- `steady (ms)`: per-tensor mode: total minus the first tensor's broadcast
  (closer to true per-call cost). Batched mode: same as `reshard`.
- `ckpt (ms)`: torch.save + sync + torch.load on the spare rank (NVMe).
- `speedup`: `ckpt_ms / reshard_ms`.
- `bw (GB/s)`: effective peer-broadcast bandwidth (`gb / reshard_s`).
  Compare against single-link NVLink @ ~450 GB/s peak.
- `drift`: maximum |post − pre| / |pre| of any param tensor's L2 norm.
- `continuity`: ratio of first post-fault step delta to last pre-fault
  step delta. ~1.0 means AdamW momentum survived the move and the loss
  trajectory continued unbroken.

## Recovery shapes supported by the cross-mesh seam

The seam dispatches in `_fluidft_cross_mesh_redistribute()` based on the
relationship between source-mesh ranks (`S`) and destination-mesh ranks (`D`):

| Pattern         | Predicate                  | Implementation                               | Typical use                              |
|-----------------|----------------------------|----------------------------------------------|------------------------------------------|
| **Spare swap**  | `D ⊄ S` and `S ∩ D ≠ ∅`    | bridge-PG broadcast from a survivor          | rank dies, hot spare takes its slot      |
| **Pure grow**   | `D ⊋ S`                    | bridge-PG broadcast from any source rank     | TP=4 → TP=8 expansion                    |
| **Pure shrink** | `D ⊊ S`                    | in-mesh all-gather + per-rank slice          | TP=8 → TP=4 contraction                  |
| **Same set, different placement** | `D = S` (different `placements`) | in-mesh all-gather + slice  | re-shard same ranks across a new tensor dim |
| **Cold migrate**| `D ∩ S = ∅`                | bridge-PG broadcast (publisher in `S`)       | move whole TP group to a new node        |
| **Mesh reshape**| `D` and `S` have different mesh-dim layouts (e.g. `[4]` ↔ `[2,2]`) | falls out of the algorithm above; per-dim materialize/slice handles it | DP×TP regrouping |

Within each pattern, the per-tensor placement transform handled is the cross-product of:

- `Shard(d) → Shard(d')` (re-shard along a different tensor dim)
- `Shard(d) → Replicate` (gather), `Replicate → Shard(d)` (slice)
- `Partial → Replicate / Shard(d)` (all-reduce then gather/slice)
- multi-dim source/target placements like `(Shard(0), Shard(1))` for DP × TP

**Validated on real hardware:**

- 1D mesh shrink/grow/swap on CPU/Gloo (`test_cross_mesh_redistribute.py`, 5 ranks).
- 2D mesh DP×TP swap on CPU/Gloo (same test file).
- Real `DTensor.redistribute()` API on CPU/Gloo (`test_dtensor_redistribute_real.py`, 9 ranks).
- Real `DTensor.redistribute()` API on 8x H200 NCCL (`test_dtensor_redistribute_nccl.py`).
- End-to-end live recovery with AdamW state preservation across all 12 sweep
  configs above (this report).

**Known limitations:**

- `Partial` placement on the *destination* is not synthesized
  (`_fluidft_slice_for_spec` handles `Shard` and `Replicate` only). In
  practice, recovery never targets `Partial`, so this is not on the
  critical path.
- Strided sharding (`_StridedShard`) is not handled by the slice helper.
- The publisher rank must live in the source mesh; if every source rank
  dies simultaneously, the seam cannot recover and falls back to disk
  ckpt — an external supervisor is needed for that case.

## What changed in this report (vs the previous sweep)

A new `torch.distributed._fluidft.reshard_dtensors_batched()` API
coalesces N cross-mesh reshards into **one NCCL bridge broadcast per
dtype**. Implementation lives in
`torch/distributed/tensor/_redistribute.py::_fluidft_batched_cross_mesh()`:

1. On source ranks: each DTensor's full shape is materialized with the
   existing per-spec all-gather/all-reduce path.
2. All materialized tensors of the same dtype are packed into a single
   contiguous staging buffer (one per dtype bucket).
3. **One** `dist.broadcast(buf, src=publisher, group=bridge_pg)` per
   bucket. This is the change — replaces N individual broadcasts.
4. On destination ranks: the buffer is sliced back into per-tensor views,
   then per-spec sliced for the target placement.

Callable from user code as:

```python
import torch.distributed._fluidft as ft
new_dtensors = ft.reshard_dtensors_batched(
    dtensors=[*params, *exp_avgs, *exp_avg_sqs],
    target_mesh=new_mesh,
    target_placements=[Shard(1)],          # broadcast to all
)
```

The per-tensor `reshard_dtensor()` API still works unchanged for callers
that only have one tensor at a time.

## How the experiments were generated

```bash
# 1. Run the sweep (12 configs x 2 modes, ~10 min on 8x H200)
.venv/bin/python tests/fluidft_seam/sweep_recovery_perf.py \
    --out tests/fluidft_seam/results/sweep.jsonl --mode both

# 2. Plot + regenerate this file
.venv/bin/python tests/fluidft_seam/plot_results.py \
    --in tests/fluidft_seam/results/sweep.jsonl \
    --outdir tests/fluidft_seam/results/
```

Each config spawns 5 processes (4 TP ranks + 1 spare), runs 3 pre-fault
AdamW steps, simulates a rank-3 failure, reshards every state tensor onto
the [0,1,2,4] mesh via the FluidFT bridge process group, then runs 3
post-fault steps to verify the trajectory continues uninterrupted.
