# PyTorch patches

This directory holds the targeted modifications to upstream PyTorch that the
performance evaluation in the thesis relies on. Each patch is small and
isolated, applied against a pinned upstream commit.

## Inventory and status

| ID | What | Rationale | Status |
|---|---|---|---|
| 0001 | `DeviceMesh.mesh_dim_types` | First-class axis type metadata on the upstream object so the planner doesn't carry a side dict. | **Applied** (in-place to installed `torch==2.11.0+cu130`) |
| 0002 | Cross-mesh `DTensor.redistribute` (shrink **and** grow subcases) | Remove the `NotImplementedError` at `torch/distributed/tensor/_redistribute.py:1462` and route to `_fluidft_cross_mesh_redistribute`. That helper handles two subcases: (a) **shrink** -- `target_mesh.ranks ⊆ current_mesh.ranks` -- via one allgather on the source mesh + a local slice on the target mesh, the canonical post-`Shrink` path; (b) **grow** -- `target_mesh.ranks ⊄ current_mesh.ranks` -- via `_fluidft_grow_redistribute`, which expects a bridge process group spanning `source ∪ target` and a publisher rank, then runs allgather-on-source + broadcast-on-bridge + slice-on-target. The bridge PG is supplied by `fluidft.ops.bridge_pg` through a module-level provider hook. | **Applied** (in-place to installed `torch==2.11.0+cu130`) |
| 0003 | NCCL abort-and-continue API anchor | Adds the FluidFT force-shutdown hook used after NCCL reports a hard peer failure. The Python runtime calls this before survivor-only Gloo/NCCL rebuild. Full bounded NCCL watchdog teardown still requires rebuilding the vendored fork with the C++ side of this patch. | **Applied in vendor tree / rebuild required for wheel** |
| 0004 | Dynamic pipeline stage repartitioning | Add `redistribute_stages(new_assignment, source_state)` to `torch.distributed.pipelining` for in-place layer movement and schedule rebuild. Without this, Staged Shrink degrades to checkpoint-roundtrip (minutes). | **Pending** (P4) |

## Why we don't fork what already exists

`dist.split_group` was added in PyTorch 2.4 and remains the preferred primitive
for `ncclCommSplit`-based PG rebuilds when the parent communicator is healthy
enough to split. FluidFT calls it from the runtime rendezvous path and falls
back to force-shutdown plus `new_group` when split is unavailable or fails,
which is the expected hard-fault path after a SIGKILL.

The patches we **do** carry are real upstream gaps — features that genuinely
do not exist in stock PyTorch and that the grammar's quoted recovery latencies
cannot achieve without them.

## Pinned commit

We target `torch==2.11.0+cu130` from PyPI as the baseline. Patches are
expected to apply cleanly against the corresponding upstream tag. If you need
a different baseline, expect to manually rebase the diffs.

## Apply

```bash
cd /path/to/your/pytorch
for p in /path/to/fluidft/patches/00*.patch; do
  git apply "$p" || { echo "Failed to apply $p"; exit 1; }
done
# Then rebuild from source. See https://github.com/pytorch/pytorch#from-source
```

The current patch files in this directory are placeholders; they will be
filled in as each forked feature lands (P2 / P3 / P4 in the implementation
plan).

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
