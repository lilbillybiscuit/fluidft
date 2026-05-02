# PyTorch patches

This directory holds the targeted modifications to upstream PyTorch that the
performance evaluation in the thesis relies on. Each patch is small and
isolated, applied against a pinned upstream commit.

## Canonical baseline: vendored fork at `torch==2.13.0a0+git1f19af4`

The thesis numbers and CI both run against the vendored PyTorch tree at
`vendor/pytorch/`, which carries all three patches pre-applied to
`torch==2.13.0a0+git1f19af4`. Building from `vendor/pytorch/` is the
supported path for reproducing the hardware experiments. The standalone
diffs in this directory are the same patches re-formatted against
`torch==2.11.0+cu130` for users who are pinned to an older release-channel
PyTorch and want to apply them by hand; expect to rebase if your wheel is
on a different version.

## Inventory and status

| ID | What | Rationale | Status |
|---|---|---|---|
| 0001 | `DeviceMesh.mesh_dim_types` | First-class axis type metadata on the upstream object so the planner doesn't carry a side dict. | **Applied** (vendor/pytorch/, `torch==2.13.0a0`); standalone diff targets `torch==2.11.0+cu130` |
| 0002 | Cross-mesh `DTensor.redistribute` (shrink **and** grow subcases) | Remove the `NotImplementedError` at `torch/distributed/tensor/_redistribute.py:1462` and route to `_fluidft_cross_mesh_redistribute`. That helper handles two subcases: (a) **shrink** -- `target_mesh.ranks ⊆ current_mesh.ranks` -- via one allgather on the source mesh + a local slice on the target mesh, the canonical post-`Shrink` path; (b) **grow** -- `target_mesh.ranks ⊄ current_mesh.ranks` -- via `_fluidft_grow_redistribute`, which expects a bridge process group spanning `source ∪ target` and a publisher rank, then runs allgather-on-source + broadcast-on-bridge + slice-on-target. The bridge PG is supplied by `fluidft.ops.bridge_pg` through a module-level provider hook. | **Applied** (vendor/pytorch/, `torch==2.13.0a0`); standalone diff targets `torch==2.11.0+cu130` |
| 0003 | NCCL abort-and-continue hooks (C++ + Python) | Adds the thread-safe registry in `torch/csrc/distributed/c10d/fluidft_recovery.{h,cpp}`, calls into it from `ProcessGroupNCCL::WorkNCCL::wait` and the DDP reducer, and exposes `set_exception_callback` / `set_reducer_bucket_callback` / `set_bridge_pg_provider` / `force_shutdown_process_group` under `torch.distributed._fluidft`. This is what the FluidFT `AbortMonitor` calls into to interrupt a stuck NCCL collective on peer death. | **Applied** (vendor/pytorch/, `torch==2.13.0a0`); requires a from-source build for the C++ side |
| 0004 | Dynamic pipeline stage repartitioning | Add `redistribute_stages(new_assignment, source_state)` to `torch.distributed.pipelining` for in-place layer movement and schedule rebuild. Without this, Staged Shrink lowers to checkpoint round-trip (minutes); the executor delegates around the missing primitive via FluidFT's own `PipelineRuntime`. | **Pending** |

## Why we don't fork what already exists

`dist.split_group` was added in PyTorch 2.4 and remains the preferred primitive
for `ncclCommSplit`-based PG rebuilds when the parent communicator is healthy
enough to split. FluidFT calls it from the runtime rendezvous path and falls
back to force-shutdown plus `new_group` when split is unavailable or fails,
which is the expected hard-fault path after a SIGKILL.

The patches we **do** carry are real upstream gaps — features that genuinely
do not exist in stock PyTorch and that the grammar's quoted recovery latencies
cannot achieve without them.

## Reproducing the thesis results: use the vendored fork

The hardware experiments in Chapter 5 (the SIGKILL recovery trace, the
inline cross-mesh recovery sweep, the arrangement matrix, the DP-peer
recovery sweep) all use the vendored PyTorch fork at `vendor/pytorch/`,
which is `torch==2.13.0a0+git1f19af4` with all three patches pre-applied.
That fork must be built from source (CUDA build) for the C++ side of
patch 0003 to take effect; the build instructions are in `vendor/README.md`.

The planner-only experiments (capacity cliff, state availability,
matrix harness, 100k-rank scale simulation) and the unit/property test
suites are torch-version-agnostic and run against any release-channel
PyTorch wheel ≥ 2.4.

## Applying the standalone diffs to a different baseline

If you are pinned to a different upstream PyTorch and want to apply the
patches by hand:

```bash
cd /path/to/your/pytorch
for p in /path/to/fluidft/patches/00*.patch; do
  git apply "$p" || { echo "Failed to apply $p"; exit 1; }
done
# Then rebuild from source. See https://github.com/pytorch/pytorch#from-source
```

Expect to rebase the diffs if you are not on `torch==2.11.0+cu130`. Patch
0003 is C++-and-pybind heavy and will only take effect after a full
from-source rebuild of `torch._C` and `libtorch_cpu`.

## Empirical note on `ncclCommSplit` (April 2026)

The thesis claim that `ncclCommSplit` enables sub-millisecond PG rebuild is
**multi-node-specific.** On the 8 × T4 single-node bench used for the bring-up
work in this repo, with `torch==2.11.0+cu130` and bundled NCCL 2.28.9, the
`tests/integration/test_pg_rebuild.py` benchmark shows that

  - `dist.split_group` (= `ncclCommSplit`) and
  - `abort() + dist.new_group` (= `ncclCommInitRank` after teardown)

are **statistically indistinguishable** at roughly 50 ms per rebuild on 4
ranks (median over 5 warm iterations). Both are dominated by the cost of
NCCL channel + topology setup for the new communicator, which is paid in
both paths. The bootstrap-elimination win that `ncclCommSplit` provides is
TCPStore-RTT savings, which only become a dominant cost on multi-node
clusters with non-trivial rendezvous latency.

Implications for the recovery model:

  1. The `Quiesce + RebuildGroups` cost in §6 of the grammar is hardware-
     dependent; on single-node it is ~50 ms regardless of which path is taken.
  2. The `ncclCommSplit` path remains preferred because it (a) cannot fail
     on a still-responsive subset, (b) avoids the `abort` step's latency
     when there are pending collectives, and (c) on multi-node will be
     dramatically faster.
  3. For single-node deployments the realistic optimization for
     microsecond-class recovery is **not** PG rebuild but **avoiding rebuild
     altogether** — keep the parent comm and zero out the dropped rank's
     contribution via a weighted all-reduce hook (see `fluidft.ddp_hook`).
     This is the `Bypass`/`Rebalance` path in the grammar.

The benchmark in `tests/integration/test_pg_rebuild.py` therefore asserts
*correctness* of both paths (each returns a usable PG) and only **reports**
the wall-clock numbers; no performance lower bound is enforced. The
multi-node speedup claim will need to be validated separately when a
multi-node testbed becomes available.
