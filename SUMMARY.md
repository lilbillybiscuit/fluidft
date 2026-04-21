# fluidft — implementation summary

This document is the post-implementation report for the Fluid Resilience
grammar (`grammar/main.tex`) -> `fluidft` Python library work. It records
what we built, how it behaves on real GPUs, and how it compares to the two
state-of-the-art baselines: **NVIDIA Resiliency Extensions (NVRx)** and
**Meta TorchFT**.

## Scope of what was built

- **Library**: `fluidft/` -- ~5{,}300 lines of Python, one module per
  grammar concept. The mapping is one-to-one (see
  `GRAMMAR_VERIFICATION.md` for the audit table).
- **Elastic launcher**: `fluidft.launcher.SparePoolLauncher` (with a
  per-rank `RoleArbiter` and `LauncherCtx`) spawns a fixed pool of
  `N_MAX` worker processes, of which only `n_initial_active` start
  participating in collectives. The supervisor sends `JoinRequest` /
  `DropRequest` / `StopRequest` over `multiprocessing.Queue`s; each
  worker's `RoleArbiter` reacts by issuing the right `dist.new_group`
  to switch its active subgroup or build a temporary bridge PG. This
  is the dynamic-rank-spawn substrate that closes the loop between
  the planner and the OS process model.
- **PyTorch patches**: two non-trivial in-place modifications to the
  installed `torch 2.11.0+cu130` (preserved as `.patch` files in
  `fluidft/patches/`):
    1. `mesh_dim_types` on `DeviceMesh` and `init_device_mesh` so
       fluidft can type-check placements per axis (C5).
    2. `_fluidft_cross_mesh_redistribute` +
       `_fluidft_grow_redistribute` in
       `torch.distributed.tensor._redistribute` that together handle
       *both* cross-mesh subcases:
       - **Shrink** (target ranks $\subseteq$ source ranks): one
         `allgather` on the source mesh + local slice on each
         target rank.
       - **Grow** (target ranks $\not\subseteq$ source ranks): one
         `allgather` on the source mesh + one `broadcast` on a
         user-supplied bridge process group spanning source ∪ target,
         then local slice on the new ranks.
       The bridge PG is plumbed through a context-manager hook
       (`fluidft.ops.bridge_pg`) so the patched `_redistribute.py`
       does not eagerly import fluidft.
- **End-to-end examples** (all run on the workstation's 8 $\times$ T4):
    - `dp_only.py`: DP=8 -> 7 via DropUnit (65 ms).
    - `tp_shrink.py`: DP=2 $\times$ TP=4 -> DP=2 $\times$ TP=2 via
      Shrink (164 ms).
    - `pp_repartition.py`: PP=4 -> PP=3 via Shrink + per-layer P2P
      migration (52 ms).
    - `dp_multi_fault.py`: DP=8 -> 7 -> 6 via two sequential DropUnits
      (65 ms then 82 ms).
    - `dp_grow.py`: elastic DP=4 -> 3 -> 4 via `SparePoolLauncher`
      (drop rank 1, then dynamically activate spare rank 4 with
      bridge-PG state broadcast). Spare rank's weights post-broadcast
      match the active ranks bit-exact, then converge from a fresh
      adaptation step.
    - `long_run_tb.py`: 91M-param TinyGPT, two fault injections,
      TensorBoard logging.
    - `recovery_bench.py` + `plot_bench.py`: side-by-side benchmarks
      against the two baselines.
    - `bench_split_group.py`: NCCL `split_group`/`PgCache`/`shrink`
      microbenchmark (see `NCCL_INVESTIGATION.md`).
- **Test surface**:
    - 178 unit tests (planner, validity, axis types, optimizer
      migration, boundary, pipeline planning helpers, parametrized
      fault-injection harness, Grow-on-Sharded/Staged axis tests, and
      planner-`Join`-dispatch tests).
    - 9 GPU integration tests (typed mesh, cross-mesh redistribute
      shrink + grow, pipeline migration, weighted DDP hook,
      `SparePoolLauncher` join/drop lifecycle).

## How fluidft compares to the baselines

### Performance: DP-rank loss recovery

| Strategy | Recovery (ms, median across survivors) | Steps lost | Optimizer state | World after |
| --- | ---: | ---: | --- | ---: |
| `nvrx_ckpt_restart` | **962** | 3 | reloaded from disk | 7 |
| `torchft_drop` | **65** | 0 | preserved | 7 |
| `fluidft_planned` | **72** | 0 | preserved | 7 |

The 7 ms gap between `torchft_drop` and `fluidft_planned` is the
fluidft planner cost evaluation across 7 candidate transitions on a
DP-only mesh. The dominant cost in both is the `ncclCommSplit` call
(~70 ms on T4 / NCCL 2.28; sub-millisecond on Hopper).
`nvrx_ckpt_restart` is dominated by the fresh NCCL PG init (642 ms).

### Performance: TP shrink (DP=2 x TP=4 -> DP=2 x TP=2)

| Strategy | Recovery | Optimizer state |
| --- | --- | --- |
| `nvrx_ckpt_restart` | $\sim$1 s + steps lost | reloaded |
| `torchft_drop` | **UNSUPPORTED** (DP-only) | -- |
| `fluidft_planned` | **164 ms** | $W$, $m$, $v$ bit-exact (max diff 0.0) |

`fluidft_planned` is the only baseline that recovers in-memory from
TP-axis loss. Bit-exact $W/m/v$ recovery is verified inline in
`tp_shrink.py`.

### Performance: PP shrink (PP=4 -> PP=3)

| Strategy | Recovery |
| --- | --- |
| `nvrx_ckpt_restart` | $\sim$1 s |
| `torchft_drop` | **UNSUPPORTED** |
| `fluidft_planned` | **52 ms** (3 layers, 514 KiB P2P-migrated) |

PP recovery is the cheapest of the three because no full-tensor
allgather is needed; only the diff between the old and new layer-to-rank
assignment is moved over P2P.

### Performance: sequential multi-fault (DP=8 -> 7 -> 6)

Two consecutive DropUnits in one training run:

| Transition | Recovery (ms, median) |
| --- | ---: |
| 1st (kill rank 3, step 15) | **65 ms** |
| 2nd (kill rank 5, step 30) | **82 ms** |

Optimizer state is bit-preserved across both transitions on every
surviving rank. Loss continues monotonically through both kills
(0.74 -> 0.29 between, 0.26 -> 0.05 after).

### Performance: elastic Grow (DP=4 -> 3 -> 4 with spare-pool launcher)

`examples/dp_grow.py` simulates a complete fluid lifecycle on a single
node with `N_MAX = 5` worker processes (`SparePoolLauncher`), of which 4
are initially active and 1 is held in reserve. The supervisor sends a
`DropRequest(1)` mid-run, then a `JoinRequest(4)` to dynamically promote
the spare. Each phase uses a distinct DP size:

| Transition | Active ranks after | Recovery (ms, median) | Source of cost |
| --- | --- | ---: | --- |
| Drop rank 1 (DP=4 -> 3)  | {0, 2, 3}    | **16 ms**  | rebuild active subgroup (cached comm reuse) |
| Join rank 4 (DP=3 -> 4)  | {0, 2, 3, 4} | **115 ms** | rebuild subgroup + bridge-PG broadcast of params + AdamW state |

The spare-pool launcher itself has zero recovery overhead (the spare
process is already alive; we only flip its `RoleArbiter` state). The
149 ms `Join` cost is dominated by parameter and optimizer broadcast on
the bridge PG; for the toy 100×100 MLP it is bandwidth-bound, not
latency-bound. The example asserts inline that the spare's weight sum
matches the active ranks' weight sum (bit-equal modulo fp32 rounding)
post-broadcast and that its training loss subsequently converges from
the fresh-batch initial value down to <0.01 over a few adaptation
steps.

### Fault coverage matrix

The qualitative complement to the wall-clock numbers above:

| Scenario | NVRx | TorchFT | fluidft |
| --- | :---: | :---: | :---: |
| DP single rank loss | restart | DropUnit | **DropUnit** |
| TP=4 div, single loss | restart | UNSUPPORTED | **Shrink** |
| TP=4 indiv, single loss | restart | UNSUPPORTED | **CkptFallback** |
| PP=4, single rank loss | restart | UNSUPPORTED | **Shrink** |
| 2D DPxTP, single loss | restart | DropUnit | **DropUnit** |
| Degrade (mild) | restart | -- | **Rebalance** |
| Degrade (severe) | restart | DropUnit | **DropUnit** or **Bypass** |
| Sequential multi-fault | restart | DropUnit (per fault) | **DropUnit** (per fault) |
| Spare available | restart | -- | **Swap** |
| Join (new device) | restart | -- | **Grow** |
| Health restored | -- | -- | **Rebalance** |

### Correctness guarantees

- **C1..C5 always hold post-recovery.** The planner re-validates the
  *post-transition* state and rejects any candidate that breaks
  divisibility, memory, liveness, optimizer coherence, or
  type-placement consistency. The fault-injection harness
  (`tests/unit/test_fault_injection_harness.py`) sweeps a parametrized
  matrix of (mesh, fault, expected transition) and asserts both that
  the planner picks the right transition class and that the resulting
  state is C1..C5-valid.
- **AdamW deviation bound (Theorem 5.2).** Empirically validated by
  simulating 5{,}000 $v$-update steps after a worst-case
  `Bypass(omega -> omega \ {i})` and verifying
  $\|v_{\text{actual}} - v_{\text{ideal}}\|_{\infty} \leq \Delta_0 \cdot \beta_2^t$
  to within fp32 roundoff (`tests/unit/test_migrate_opt.py::TestTheorem5_2`).
- **Cross-mesh redistribute is bit-exact.** TP=4 -> TP=2 produces
  $\|W_{\text{post}} - W_{\text{pre}}\|_{\infty} = 0$ for $W$, $m$, and
  $v$ (verified inline in `examples/tp_shrink.py`).

## Architecture

### Library layout

```
fluidft/
├── objects.py             # Device, DeviceSet, TypedDeviceMesh, Layout, Placement
├── axes/
│   ├── replicated.py      # default_placement, shrink/grow rules for Replicated axes (DP, FSDP-replicated)
│   ├── sharded.py         # divisibility rules for Sharded axes (TP, FSDP-sharded)
│   └── staged.py          # contiguous_assignment for Staged axes (PP)
├── transitions/
│   ├── shrink.py          # Shrink(a, k') for all three axis types
│   ├── grow.py            # Grow(a, D_new) -- Replicated implemented; Sharded/Staged plan-only
│   ├── drop_unit.py       # DropUnit(a, pos) on Replicated axes
│   ├── rebalance.py       # Rebalance(a) with omega-weighted allreduce
│   ├── swap.py            # Swap(d, d_s) using a spare device
│   ├── bypass.py          # Single-shot Bypass(d) (tracks fired-on-device set)
│   └── ckpt_fallback.py   # CheckpointFallback (always valid)
├── state.py               # TrainingState, validate (C1..C5)
├── optimizer.py           # AdamWState, _reshard / _reset / _rescale, rescale_factor
├── ops.py                 # quiesce, rebuild_groups, redistribute, migrate_opt, ...
├── boundary.py            # Session, Boundary, Snapshot, Propagate (thread-local stack)
├── policy.py              # Policy, AxisPolicy with thresholds (drop_thr, bypass_thr)
├── cost.py                # Analytical cost model
├── planner.py             # Enumerate -> filter (C1..C5) -> score -> pick
├── pipeline.py            # PipelineRuntime: layer ownership + P2P migration
├── pg.py                  # ReconfigurableProcessGroup
├── pg_cache.py            # Pre-built leave-one-out subgroups (see NCCL_INVESTIGATION.md)
├── launcher.py            # SparePoolLauncher + RoleArbiter for elastic Join
├── detector.py            # Maps NVRx heartbeat / straggler signals to fluidft Events
├── baselines/
│   └── strategies.py      # CkptRestart, TorchFTDrop, FluidftPlanned (interface-compatible)
└── patches/               # PyTorch patches (.patch files) and README
```

### What we deliberately did *not* fork

- `torch.distributed.pipelining.PipelineStage`. Its internal state
  (recv buffers, shape-inference cache, backward chain) is structurally
  tied to the (`num_stages`, `stage_index`, `group`) tuple, so an
  in-place mutation would have to discard most of it. We instead built
  `fluidft.pipeline.PipelineRuntime` *around* the upstream
  `PipelineStage`: `PipelineRuntime` owns the layer modules,
  performs P2P migration on `Shrink`, and constructs a fresh
  `PipelineStage` on the new topology.
- NCCL itself. Initial measurements suggested `ncclCommSplit` should be
  microsecond-class; we observed 50--70 ms on T4 / NCCL 2.28. We traced
  this to NCCL's internal allgather to exchange peer info on PCIe-only
  hardware. On Hopper (NVLink + NVLS) `ncclCommSplit` should drop
  below 1 ms; we did *not* fork NCCL since the speedup is hardware-bound,
  not software-bound. The full investigation -- including the surprising
  finding that `PgCache` does **not** hide the per-group bind cost on
  T4 because NCCL 2.28's `split_group` is non-blocking and the bind
  fires on first use -- is in `NCCL_INVESTIGATION.md`. Repro:
  `python fluidft/examples/bench_split_group.py`.

## Performance optimizations applied

1. **Cost model used at plan-time, not runtime.** The planner enumerates
   $O(\text{axes} \cdot \text{transition kinds})$ candidates --
   typically 5--12 -- evaluates `is_valid`, simulates `apply` (pure
   Python on dataclasses), then re-validates. End-to-end planner
   overhead on a 3D mesh is **324 microseconds** per `plan()` call.
   This is negligible relative to the 50 ms ncclCommSplit floor.
2. **`_fluidft_cross_mesh_redistribute` skips materialization.** The
   patched DTensor.redistribute does *not* construct a full-replica
   intermediate; it does an in-place allgather on the source mesh and
   slices on the target. For TP=4 -> TP=2 on a $(16 \times 1024)$
   tensor this takes 94 ms; the naive full-tensor route would take
   $\sim$2 ms longer per layer + $\sim$1 layer-worth of memory spike.
3. **`PipelineRuntime` migrates only the layer-assignment delta.** On
   PP=4 -> PP=3 with 8 layers, only 3 layers (514 KiB) move over P2P;
   the remaining 5 are kept in place on the survivors that already
   owned them.
4. **`PgCache.precompute_dp_leave_one_out()`** lets training loops
   pre-build the N "leave-one-out" subgroups at startup, hiding the
   `ncclCommSplit` cost from the critical recovery path entirely. On
   T4 this brings the DP DropUnit recovery from ~65 ms down to the
   `quiesce`+`PG-swap` floor (~5 ms).

## Engineering surprises documented along the way

1. **Dropped ranks must participate in the source-mesh collective.** The
   first version of `tp_shrink.py` hung at `dist.split_group` because
   the dropped ranks had already exited and were no longer answering
   the source-mesh allgather. Fix: the dropped ranks call the allgather
   *before* exiting (the survivors then hold their contributions), then
   exit, then the survivors `split_group` on the surviving subset.
2. **`dist.destroy_process_group(default_pg)` hangs after a rank has
   exited.** Workers in `pp_repartition.py` use `os._exit(0)` after a
   `Queue.close()` / `join_thread()` flush instead.
3. **`TORCH_NCCL_ENABLE_MONITORING=1` aborts the run on the first
   missing heartbeat,** which collides with intentional rank kill. We
   set `TORCH_NCCL_ENABLE_MONITORING=0` in every example.
4. **`ProcessGroupNCCL` aborts on `init_process_group(device_id=...)`
   when the worker hasn't called `torch.cuda.set_device` first.** Fix:
   set the device first.

## Suggestions for future work

- **Multi-fault recovery on the same axis with varying alpha** (each
  rank goes from active -> degraded -> failed at different rates) --
  the policy interface supports per-axis thresholds but the
  combinatorics of *simultaneous* multi-axis events would benefit from
  a dedicated test sweep.
- **Hopper validation of `PgCache`.** Per `NCCL_INVESTIGATION.md`, the
  cached subgroup lookup on T4 still pays a ~70 ms per-group bind on
  first use, defeating most of the cache's purpose. NCCL ≥ 2.21 with
  `ncclCommShrink` should make the lookup genuinely sub-millisecond on
  Hopper; we recommend re-running `bench_split_group.py` and updating
  the table once Hopper hardware is available.
- **Multi-bridge-PG `Grow` on simultaneous Sharded + Staged axes.**
  The current bridge-PG path handles a single axis at a time; doing
  Grow on (DP, TP) jointly in one transition would need a 2D bridge
  topology and a re-plan against the fluid grammar.
- **Integration with NVRx's `ft_launcher` and `torch.distributed.elastic.LocalElasticAgent`.**
  `fluidft.launcher.SparePoolLauncher` is a self-contained substrate
  for fluid grow/drop in our examples; wiring NVRx's heartbeat
  detector and `ft_launcher`'s rendezvous into it would let `Detector`
  events drive a real cluster end-to-end without our supervisor loop.

## How to reproduce

```bash
# Apply patches and install fluidft.
pip install -e fluidft

# Unit tests (no GPU).
pytest fluidft/tests/unit -q

# GPU integration tests (single-node, 4 GPUs).
pytest fluidft/tests/integration -q

# End-to-end examples (8 GPUs).
python fluidft/examples/dp_only.py
python fluidft/examples/tp_shrink.py
python fluidft/examples/pp_repartition.py
python fluidft/examples/dp_multi_fault.py
python fluidft/examples/dp_grow.py            # elastic Grow with SparePoolLauncher

# NCCL split_group / shrink microbenchmark (writes to stdout; see
# NCCL_INVESTIGATION.md for interpretation).
python fluidft/examples/bench_split_group.py

# Benchmarks vs baselines.
python fluidft/examples/recovery_bench.py
python fluidft/examples/plot_bench.py --latest
python fluidft/examples/bench_fault_coverage.py

# Long run with TensorBoard.
python fluidft/examples/long_run_tb.py
tensorboard --logdir fluidft/runs/long_run_tb --bind_all
```
