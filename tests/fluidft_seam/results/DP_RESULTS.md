# FluidFT DP=2 Recovery Sweep

This sweep tests recovery with an explicit data-parallel dimension:

- source mesh: `[[0,1,2], [3,4,5]]` (`DP=2`, `TP=3`)
- destination mesh: `[[0,1,6], [3,4,5]]`
- placement: `(Replicate(), Shard(1))`
- rank `2` is treated as failed, rank `6` is the hot spare, rank `5` is the DP-peer donor

Unlike the TP-only sweep, the `dp-peer` mode does **not** require the failed rank to participate: the matching shard already exists in the other DP replica.

## Headline Numbers

- **dp-peer**: median latency **3.80 ms**, median speedup vs disk **62.4x**, peak effective bandwidth **274.5 GB/s**.
- **generic-batched**: median latency **702.20 ms**, median speedup vs disk **0.6x**, peak effective bandwidth **3.4 GB/s**.
- Maximum parameter drift: **0.00e+00**.
- Every run preserved post-fault AdamW trajectory continuity.

## Plots

![DP recovery latency](dp_latency.png)

![DP speedup](dp_speedup.png)

## Results

| tag | mode | total GB | spare GB | recovery ms | disk ms | speedup | GB/s | drift | continuity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small-4x2048x1536 | dp-peer | 0.15 | 0.05 | 1.09 | 26.90 | 24.6x | 46.1 | 0.0e+00 | 0.9600 |
| small-4x2048x1536 | generic-batched | 0.15 | 0.05 | 1002.83 | 28.52 | 0.0x | 0.1 | 0.0e+00 | 0.9600 |
| depth-16x2048x1536 | dp-peer | 0.60 | 0.20 | 2.33 | 89.24 | 38.4x | 86.5 | 0.0e+00 | 0.9615 |
| depth-16x2048x1536 | generic-batched | 0.60 | 0.20 | 702.20 | 94.03 | 0.1x | 0.3 | 0.0e+00 | 0.9615 |
| depth-64x2048x1536 | dp-peer | 2.42 | 0.81 | 5.90 | 367.94 | 62.4x | 136.5 | 0.0e+00 | 1.0400 |
| depth-64x2048x1536 | generic-batched | 2.42 | 0.81 | 475.55 | 378.33 | 0.8x | 1.7 | 0.0e+00 | 1.0400 |
| width-16x4096x3072 | dp-peer | 2.42 | 0.81 | 3.80 | 376.14 | 99.0x | 211.9 | 0.0e+00 | 1.0000 |
| width-16x4096x3072 | generic-batched | 2.42 | 0.81 | 607.18 | 369.03 | 0.6x | 1.3 | 0.0e+00 | 1.0000 |
| large-16x8192x6144 | dp-peer | 9.66 | 3.22 | 11.74 | 2287.56 | 194.9x | 274.5 | 0.0e+00 | 1.0000 |
| large-16x8192x6144 | generic-batched | 9.66 | 3.22 | 956.47 | 2276.62 | 2.4x | 3.4 | 0.0e+00 | 1.0000 |

## Interpretation

With DP=2, the exact lost TP shard already exists on the matching DP peer. The `dp-peer` path therefore copies only the spare-local shard state, not the full global tensor, and it works even when the failed rank cannot participate.

The `generic-batched` path remains useful as a controlled-failover baseline and for cases without a valid DP-peer donor, but it must materialize and broadcast full tensors. That is intentionally slower than the DP-peer path and is not the path a supervisor should choose for single-rank failures when DP redundancy is available.
