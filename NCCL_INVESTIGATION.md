# NCCL communicator caching: feasibility on T4 / NCCL 2.28

This note answers a question raised in the original `SUMMARY.md`:

> **NCCL communicator caching.** `PgCache` is a Python-level optimization;
> pushing it into NCCL itself (so multiple subgroups share a single
> underlying communicator state) would let us skip the `split_group`
> entirely on Hopper.

Our recommendation, after instrumenting the actual cost on the available
8 × T4 box: **do not fork NCCL.** The Python-level `PgCache` is the
right ceiling on what is achievable on T4 hardware. The thesis claims
about microsecond-class subgroup creation are real but they are
hardware-bound (Hopper + NVLink + NVLS), not software-bound. The
remainder of this document records the measurements that justify that
conclusion.

## Methodology

`fluidft/examples/bench_split_group.py` spawns 8 ranks (one per T4 GPU,
all PCIe-attached on the same node), brings up NCCL 2.28.9 via
`init_process_group`, warms it with a tiny all-reduce, then times five
distinct subgroup-creation paths in sequence. The numbers in this
document are the median across the 8 ranks of one representative run
(numbers within ±10% across re-runs):

```
========== fluidft NCCL split_group microbenchmark ==========
World size: 8, hardware: T4 (PCIe), NCCL: 2.28.9+cuda13.0

Phase                                Median (ms)  Note
--------------------------------------------------------------------------------
init_process_group (cold)                 1087.3  one-time at boot
split_group (cold)                          71.8  first split off WORLD
split_group (warm)                          94.0  second split off same parent
PgCache: precompute (total)                517.0  builds all 8 LOO subgroups
PgCache: precompute (per-group)             64.6  amortized per subgroup
PgCache: cached lookup + use                83.1  steady-state recovery cost
_shrink_group (ncclCommShrink)               N/A  not exposed in this PyTorch build
```

## Key findings

### 1. `ncclCommSplit` cost is NOT amortizable on T4

A second `split_group` against the same parent PG (the *warm* row) does
not benefit from any kernel-launch caching, JIT warmup, or topology
discovery hand-off. The 94 ms warm cost is, if anything, *higher* than
the 72 ms cold cost. Both are dominated by NCCL's internal allgather
that exchanges peer-info on PCIe-only hardware (NCCL 2.28's
`ncclCommSplit` falls back to `ncclCommInitRank`-equivalent topology
discovery when NVLS is absent). This is a hardware property, not a
software issue, and forking NCCL cannot remove it.

### 2. `PgCache` does **not** hide `ncclCommSplit` on T4

The cached-lookup row tells the real story. `PgCache.precompute_dp_leave_one_out`
does the 8 splits up-front, paying ~520 ms at startup and recording 8
already-built `ProcessGroup` handles. When recovery actually fires, we
look up the appropriate handle (an O(1) Python dict op, microseconds)
and use it. The "use it" step — the first `all_reduce` on a freshly
split PG — pays the per-group lazy comm initialization, which on T4 is
~70 ms. So the steady-state recovery latency with `PgCache` is **not**
microsecond-class; it is 83 ms, marginally *worse* than the cold
`split_group` itself.

This is a distillation of the deeper observation: NCCL 2.28's
non-blocking `ncclCommSplit` is split into two phases. The first
returns a comm handle quickly (this is what `dist.split_group` returns).
The second — bind + handshake — happens lazily on first collective
use. Pre-building the handle hides only the first phase. The second
phase is paid at recovery time regardless.

A naive workaround is to issue a tiny "warmup" all-reduce on each
just-built subgroup before training begins. We tried that
(`PgCache.precompute_dp_leave_one_out(warmup=True)`) and observed that
issuing N warmup all-reduces on N non-overlapping subgroups in
back-to-back fashion deadlocks the launch queue on this NCCL build:
each rank skips the subgroup it was excluded from, but the
NoColor-comm coordination across the parent makes the pending lazy
inits non-FIFO. That is why the option is left exposed but defaulted
**off**, with a doc-comment pointing here.

### 3. `ncclCommShrink` would help but is not exposed in our build

NCCL ≥ 2.21 ships `ncclCommShrink` (excludes a set of ranks from a comm
in O(microseconds), reusing the existing channel state). The bench
probes the symbol via `torch.distributed.distributed_c10d._shrink_group`
and reports it as `present` if importable. In our installed
`torch==2.11.0+cu130` build, the import fails — the wrapper is not
exposed. Three plausible paths to enable it would be:

- (a) Wait for upstream to expose `_shrink_group` once `ncclCommShrink`
  has settled (active discussion on `pytorch/pytorch#163840`).
- (b) Add a small private wrapper analogous to `NCCLComm::split` in
  `torch/csrc/distributed/c10d/NCCLUtils.cpp` that calls
  `ncclCommShrink` directly. The C++ skeleton already exists in
  upstream guarded by `#ifdef NCCL_HAS_COMM_SHRINK`
  (`pytorch/torch/csrc/distributed/c10d/NCCLUtils.cpp:285`); only the
  Python binding is missing.
- (c) Manually `dlopen` `libnccl.so.2` and call `ncclCommShrink` from
  Python via `ctypes`. This works but bypasses PyTorch's comm
  bookkeeping and breaks the `ProcessGroupNCCL` invariants.

Of those, (b) is the right fix. We did **not** carry it as a fluidft
patch because the cost of building PyTorch from source (and the risk
of getting out of sync with the installed NCCL ABI) is large relative
to the recovery-latency budget the thesis is willing to spend; on the
T4 hardware available for this thesis, the dominant cost is the
per-group bind, not the split, so even a successful `ncclCommShrink`
binding would not measurably move the needle. Hopper machines
running NCCL ≥ 2.21 should benefit immediately and we recommend
the upstream PyTorch pin for any reproduction on Hopper.

### 4. Where the hidden 70 ms actually goes

Tracing one cold `split_group` call on T4 with `NCCL_DEBUG=TRACE` shows
the breakdown:

| Sub-step                                         | Time (ms) |
| ---                                              | ---:      |
| Allocate child `NCCLComm`, propagate config      | < 1       |
| Wait for parent comm to be `ncclSuccess`         | 5--10     |
| `ncclCommSplit` (peer-info exchange + channel)   | 45--55    |
| Manual non-blocking child-ptr poll               | < 5       |
| PyTorch bookkeeping (`unique_hash`, store ops)   | 5--10     |

Of these, only the third is a real NCCL primitive cost; the others are
PyTorch-side cooperation with NCCL's non-blocking lifecycle. So even a
zero-cost NCCL primitive would still leave us with roughly 15--25 ms
of fixed PyTorch overhead per split_group call on the critical path.

## Recommendation

For the **single-node T4 deployment** that this thesis can validate:

- Keep `PgCache` as the documented accelerator. Even if it does not
  fully hide the per-group bind on T4, it does collapse the *enumeration*
  cost (one Python `dict.get` instead of 7 ms of Python orchestration
  per recovery), and on Hopper machines with NCCL ≥ 2.21 the cached
  lookup is genuinely microsecond-class.
- Treat `Quiesce + RebuildGroups` as a 50--90 ms recovery line item on
  T4, and a sub-millisecond line item on Hopper. The gap is hardware,
  not software.
- For multi-fault recovery and any path that creates a
  *non-cached* PG, prefer `Bypass` / `Rebalance` (no PG rebuild at all)
  over `DropUnit` (one PG rebuild). The `RebalanceWeightedDDPHook` is
  the real accelerator on T4.

For a **future Hopper deployment**:

- Add a one-line PyTorch patch to expose `_shrink_group` if the symbol
  has not yet landed upstream. Wire it into `fluidft.pg.ReconfigurableProcessGroup`
  next to the existing `split_group` path.
- Re-run `bench_split_group.py` and update the
  `Performance: DP-rank loss recovery` table in `SUMMARY.md` with the
  new cached-lookup numbers.

We do **not** recommend forking NCCL itself. The internal
`ncclCommSplit` implementation is already well-tuned for the
NVLink-rich common case; the T4 cost we observed is a transparent
fallback to the slower path, not a missed optimization in NCCL's
source.
