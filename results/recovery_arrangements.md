# FluidFT Recovery Results by Parallelism Arrangement

This table consolidates the measured recovery experiments into one root-level artifact.

- `DP=1, PP=1, TP=4`: TP-only cross-mesh recovery. This is a controlled-failover case: the outgoing TP rank participates long enough to publish state.
- `DP=2, PP=1, TP=3`: DP-aware recovery. The `dp-peer` mode is the hard-failure case: the failed rank does not participate because the matching DP peer already has the same TP shard.
- The `arrangement-matrix` rows vary DP/PP/TP directly using PP-stage-local tensors: a tensor belongs to one pipeline stage, is replicated across DP, and is sharded across TP.

## Headline Rows

- Largest hard-failure DP-peer recovery: **3.22 GB** local AdamW shard in **11.74 ms** (194.9x vs disk, drift 0.0e+00).
- Arrangement matrix: **8 measured DP/PP/TP combos**; largest recovered shard **2.42 GB** (DP=2, PP=1, TP=1) in **8.56 ms**; fastest combo **3.38 ms**.
- Largest TP-only batched bridge recovery: **25.77 GB** global AdamW state in **370.36 ms** (63.8x vs disk, drift 0.0e+00).

## Combined Table

| suite | DP | PP | TP | mode | hard fail? | layers | shape | model state GB | recovered shard GB | network payload GB | latency ms | disk ms | speedup | payload GB/s | drift | continuity |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tp-only | 1 | 1 | 4 | batched | no | 4 | 2048x2048 | 0.20 | 0.05 | 0.20 | 29.54 | 1214.69 | 41.1x | 6.8 | 0.0e+00 | 1.0606 |
| tp-only | 1 | 1 | 4 | per-tensor | no | 4 | 2048x2048 | 0.20 | 0.05 | 0.20 | 36.96 | 1349.87 | 36.5x | 5.4 | 0.0e+00 | 0.9429 |
| tp-only | 1 | 1 | 4 | batched | no | 16 | 1024x1024 | 0.20 | 0.05 | 0.20 | 168.24 | 1046.34 | 6.2x | 1.2 | 0.0e+00 | 1.0000 |
| tp-only | 1 | 1 | 4 | per-tensor | no | 16 | 1024x1024 | 0.20 | 0.05 | 0.20 | 462.98 | 657.66 | 1.4x | 0.4 | 0.0e+00 | 1.0000 |
| tp-only | 1 | 1 | 4 | batched | no | 8 | 2048x2048 | 0.40 | 0.10 | 0.40 | 18.67 | 752.67 | 40.3x | 21.6 | 0.0e+00 | 1.0938 |
| tp-only | 1 | 1 | 4 | per-tensor | no | 8 | 2048x2048 | 0.40 | 0.10 | 0.40 | 167.88 | 1083.43 | 6.5x | 2.4 | 0.0e+00 | 0.9143 |
| tp-only | 1 | 1 | 4 | batched | no | 16 | 2048x2048 | 0.81 | 0.20 | 0.81 | 253.20 | 1549.82 | 6.1x | 3.2 | 0.0e+00 | 1.0303 |
| tp-only | 1 | 1 | 4 | per-tensor | no | 16 | 2048x2048 | 0.81 | 0.20 | 0.81 | 277.48 | 2050.72 | 7.4x | 2.9 | 0.0e+00 | 1.0303 |
| tp-only | 1 | 1 | 4 | batched | no | 16 | 2048x2048 | 0.81 | 0.20 | 0.81 | 171.99 | 2386.68 | 13.9x | 4.7 | 0.0e+00 | 1.0303 |
| tp-only | 1 | 1 | 4 | per-tensor | no | 16 | 2048x2048 | 0.81 | 0.20 | 0.81 | 380.55 | 1287.62 | 3.4x | 2.1 | 0.0e+00 | 1.0303 |
| tp-only | 1 | 1 | 4 | batched | no | 32 | 2048x2048 | 1.61 | 0.40 | 1.61 | 71.09 | 2904.34 | 40.9x | 22.7 | 0.0e+00 | 1.0303 |
| tp-only | 1 | 1 | 4 | per-tensor | no | 32 | 2048x2048 | 1.61 | 0.40 | 1.61 | 1124.53 | 1524.51 | 1.4x | 1.4 | 0.0e+00 | 1.0303 |
| tp-only | 1 | 1 | 4 | batched | no | 64 | 2048x2048 | 3.22 | 0.81 | 3.22 | 181.95 | 3242.36 | 17.8x | 17.7 | 0.0e+00 | 0.9706 |
| tp-only | 1 | 1 | 4 | per-tensor | no | 64 | 2048x2048 | 3.22 | 0.81 | 3.22 | 567.51 | 2252.72 | 4.0x | 5.7 | 0.0e+00 | 0.9706 |
| tp-only | 1 | 1 | 4 | batched | no | 16 | 4096x4096 | 3.22 | 0.81 | 3.22 | 82.49 | 3592.08 | 43.5x | 39.0 | 0.0e+00 | 0.9429 |
| tp-only | 1 | 1 | 4 | per-tensor | no | 16 | 4096x4096 | 3.22 | 0.81 | 3.22 | 569.42 | 4180.51 | 7.3x | 5.7 | 0.0e+00 | 0.9429 |
| tp-only | 1 | 1 | 4 | batched | no | 32 | 4096x4096 | 6.44 | 1.61 | 6.44 | 422.49 | 6565.36 | 15.5x | 15.2 | 0.0e+00 | 1.0000 |
| tp-only | 1 | 1 | 4 | per-tensor | no | 32 | 4096x4096 | 6.44 | 1.61 | 6.44 | 288.45 | 6528.54 | 22.6x | 22.3 | 0.0e+00 | 1.0000 |
| tp-only | 1 | 1 | 4 | batched | no | 16 | 8192x8192 | 12.88 | 3.22 | 12.88 | 213.72 | 12018.82 | 56.2x | 60.3 | 0.0e+00 | 1.0303 |
| tp-only | 1 | 1 | 4 | per-tensor | no | 16 | 8192x8192 | 12.88 | 3.22 | 12.88 | 298.85 | 11693.62 | 39.1x | 43.1 | 0.0e+00 | 1.0303 |
| tp-only | 1 | 1 | 4 | batched | no | 64 | 4096x4096 | 12.88 | 3.22 | 12.88 | 118.79 | 12883.04 | 108.5x | 108.5 | 0.0e+00 | 1.0938 |
| tp-only | 1 | 1 | 4 | per-tensor | no | 64 | 4096x4096 | 12.88 | 3.22 | 12.88 | 1019.49 | 13422.24 | 13.2x | 12.6 | 0.0e+00 | 1.0938 |
| tp-only | 1 | 1 | 4 | batched | no | 32 | 8192x8192 | 25.77 | 6.44 | 25.77 | 370.36 | 23642.12 | 63.8x | 69.6 | 0.0e+00 | 1.0606 |
| tp-only | 1 | 1 | 4 | per-tensor | no | 32 | 8192x8192 | 25.77 | 6.44 | 25.77 | 1222.88 | 26184.80 | 21.4x | 21.1 | 0.0e+00 | 1.0606 |
| arrangement-matrix | 2 | 1 | 1 | dp-peer | yes | 16 | 4096x3072 | 2.42 | 2.42 | 2.42 | 8.56 | 469.29 | 54.8x | 282.2 | 2.2e-08 | 1.0219 |
| arrangement-matrix | 2 | 1 | 2 | dp-peer | yes | 16 | 4096x3072 | 2.42 | 1.21 | 1.21 | 4.65 | 129.41 | 27.8x | 259.7 | 2.2e-08 | 1.0219 |
| dp-aware | 2 | 1 | 3 | dp-peer | yes | 4 | 2048x1536 | 0.15 | 0.05 | 0.05 | 1.09 | 26.90 | 24.6x | 46.1 | 0.0e+00 | 0.9600 |
| dp-aware | 2 | 1 | 3 | generic-batched | no | 4 | 2048x1536 | 0.15 | 0.05 | 0.15 | 1002.83 | 28.52 | 0.0x | 0.2 | 0.0e+00 | 0.9600 |
| dp-aware | 2 | 1 | 3 | dp-peer | yes | 16 | 2048x1536 | 0.60 | 0.20 | 0.20 | 2.33 | 89.24 | 38.4x | 86.5 | 0.0e+00 | 0.9615 |
| dp-aware | 2 | 1 | 3 | generic-batched | no | 16 | 2048x1536 | 0.60 | 0.20 | 0.60 | 702.20 | 94.03 | 0.1x | 0.9 | 0.0e+00 | 0.9615 |
| dp-aware | 2 | 1 | 3 | dp-peer | yes | 64 | 2048x1536 | 2.42 | 0.81 | 0.81 | 5.90 | 367.94 | 62.4x | 136.5 | 0.0e+00 | 1.0400 |
| dp-aware | 2 | 1 | 3 | generic-batched | no | 64 | 2048x1536 | 2.42 | 0.81 | 2.42 | 475.55 | 378.33 | 0.8x | 5.1 | 0.0e+00 | 1.0400 |
| arrangement-matrix | 2 | 1 | 3 | dp-peer | yes | 16 | 4096x3072 | 2.42 | 0.81 | 0.81 | 3.38 | 85.00 | 25.2x | 238.5 | 1.8e-08 | 0.9819 |
| dp-aware | 2 | 1 | 3 | dp-peer | yes | 16 | 4096x3072 | 2.42 | 0.81 | 0.81 | 3.80 | 376.14 | 99.0x | 211.9 | 0.0e+00 | 1.0000 |
| dp-aware | 2 | 1 | 3 | generic-batched | no | 16 | 4096x3072 | 2.42 | 0.81 | 2.42 | 607.18 | 369.03 | 0.6x | 4.0 | 0.0e+00 | 1.0000 |
| dp-aware | 2 | 1 | 3 | dp-peer | yes | 16 | 8192x6144 | 9.66 | 3.22 | 3.22 | 11.74 | 2287.56 | 194.9x | 274.5 | 0.0e+00 | 1.0000 |
| dp-aware | 2 | 1 | 3 | generic-batched | no | 16 | 8192x6144 | 9.66 | 3.22 | 9.66 | 956.47 | 2276.62 | 2.4x | 10.1 | 0.0e+00 | 1.0000 |
| arrangement-matrix | 2 | 2 | 1 | dp-peer | yes | 16 | 4096x3072 | 4.83 | 2.42 | 2.42 | 10.22 | 538.04 | 52.7x | 236.4 | 2.2e-08 | 1.0219 |
| arrangement-matrix | 2 | 3 | 1 | dp-peer | yes | 16 | 4096x3072 | 7.25 | 2.42 | 2.42 | 8.63 | 592.71 | 68.7x | 279.9 | 2.2e-08 | 1.0219 |
| arrangement-matrix | 3 | 1 | 1 | dp-peer | yes | 16 | 4096x3072 | 2.42 | 2.42 | 2.42 | 15.21 | 490.92 | 32.3x | 158.8 | 2.2e-08 | 1.0219 |
| arrangement-matrix | 3 | 1 | 2 | dp-peer | yes | 16 | 4096x3072 | 2.42 | 1.21 | 1.21 | 4.65 | 131.98 | 28.4x | 259.8 | 2.2e-08 | 1.0219 |
| arrangement-matrix | 4 | 1 | 1 | dp-peer | yes | 16 | 4096x3072 | 2.42 | 2.42 | 2.42 | 9.14 | 652.78 | 71.4x | 264.4 | 2.2e-08 | 1.0219 |

## Definitions

- `model state GB`: global AdamW state for one model replica (`param + exp_avg + exp_avg_sq`).
- `recovered shard GB`: logical local state that must appear on the replacement rank after recovery.
- `network payload GB`: bytes sent through the measured recovery path. For TP-only/generic bridge modes this is the full global state; for DP-peer this is only the local shard copied from the matching DP replica.
- `latency ms`: measured recovery latency, excluding process startup and warmup.
- `disk ms`: measured disk checkpoint/load baseline for the same logical recovery path.
- `payload GB/s`: `network_payload_gb / latency_s`; this is a recovery-path effective rate, not a peak NCCL microbenchmark.

## Plots

- TP-only latency: ![TP-only latency](latency.png)
- TP-only speedup: ![TP-only speedup](speedup.png)
- TP-only batched gain: ![Batched vs per-tensor](batched_vs_pertensor.png)
- DP-aware latency: ![DP latency](dp_latency.png)
- DP-aware speedup: ![DP speedup](dp_speedup.png)
