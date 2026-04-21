# Grammar ↔ implementation cross-check

This document records the systematic check performed on every numbered
element of `grammar/main.tex` to confirm that the `fluidft` reference
implementation realizes the spec.

## Results

| Spec element | Location | Implementation | Status |
| --- | --- | --- | :---: |
| `Device`, `DeviceSet`, `Topology` | §3.1 | `fluidft.objects.Device`, `DeviceSet` | OK |
| `TypedDeviceMesh`, `Axis`, `AxisType` | §3.2 | `fluidft.objects.{TypedDeviceMesh,Axis}`, `fluidft.axes.AxisType` | OK |
| `Replicated`, `Sharded`, `Staged` | §3.2 | `fluidft.axes.{replicated,sharded,staged}` | OK |
| `Tensor`, `Placement` (Shard / Replicate / Partial) | §3.3 | `fluidft.objects.{TensorMeta,Shard,Replicate,Partial}` | OK |
| `Layout` $\Lo = (\M, \pi)$ | §3.4 | `fluidft.objects.Layout` (with optional `stage_assignment` for Staged) | OK |
| `OptimizerState` $(m, v, s)$ | §3.5 | `fluidft.state.OptimizerStateMeta` + `fluidft.optimizer.AdamWState` | OK |
| `TrainingState` tuple | §4 | `fluidft.state.TrainingState` (matches: $\D, \T, \Lo, \Oh$, no $\C$) | OK |
| C1 (Shard divisibility) | §4 | `fluidft.state.check_C1` | OK |
| C2 (Memory feasibility) | §4 | `fluidft.state.check_C2` (recomputes act-mem at post-transition micro-batch) | OK |
| C3 (Liveness) | §4 | `fluidft.state.check_C3` | OK |
| C4 (Optimizer coherence) | §4 | `fluidft.state.check_C4` | OK |
| C5 (Type-placement consistency) | §4 | `fluidft.state.check_C5` | OK |
| Fault events: `Loss`, `NodeLoss`, `Degrade`, `Join`, `Preempt`, `HealthOK` | §5 | `fluidft.events.*` | OK |
| Position mapping | Defn 5 | `fluidft.objects.TypedDeviceMesh.position_of(d)` | OK |
| `Shrink(a, k')` | §6.1 | `fluidft.transitions.shrink.Shrink` | OK |
| `Grow(a, D_new)` | §6.2 | `fluidft.transitions.grow.Grow` (Replicated, Sharded, Staged; bridge-PG cross-mesh redistribute for the Sharded case) | OK |
| `DropUnit(a, pos)` | §6.3 | `fluidft.transitions.drop_unit.DropUnit` | OK |
| `Rebalance(a)` | §6.4 | `fluidft.transitions.rebalance.Rebalance` | OK |
| `Swap(d, d_s)` | §6.5 | `fluidft.transitions.swap.Swap` | OK |
| `Bypass(d)` (single-shot) | §6.6 | `fluidft.transitions.bypass.Bypass` (raises if applied twice) | OK |
| `CheckpointFallback` | §6.7 | `fluidft.transitions.ckpt_fallback.CheckpointFallback` | OK |
| Constraints: divisibility, memory, topology | §7 | folded into C1 / C2 / `Swap.is_valid` | OK |
| `Feasible` definition | Defn 12 | `fluidft.planner.Planner.plan` (post-transition validity gate) | OK |
| Theorem 5.1 (SGD exactness) | §8 | (analytical -- no impl needed) | OK |
| Theorem 5.2 (AdamW deviation bound) | §8 | empirically validated in `tests/unit/test_migrate_opt.py::TestTheorem5_2` | OK |
| Migration rules: reshard / reset / rescale | §8.2 | `fluidft.optimizer._reshard`, `_reset`, `_rescale` (closed-form `rescale_factor`) | OK |
| Boundary, Snapshot, Session | §9 | `fluidft.boundary.{Session,Boundary,Snapshot}` (thread-local stack) | OK |
| Propagate algorithm | §9.1 | `fluidft.boundary.Session._handle_event` | OK |
| Policy + Planner | §10 | `fluidft.policy.{Policy,AxisPolicy}`, `fluidft.planner.Planner` | OK |
| Cost model | §10.2 | `fluidft.cost.cost` (returns `CostBreakdown`) | OK |
| Migration plans (Quiesce, RebuildGroups, Redistribute, MigrateOpt, BroadcastState, UpdateHook, Save/LoadCheckpoint, RebuildSchedule) | §11 | `fluidft.ops.*` | OK |

## Inconsistencies fixed during this audit

- **§7.5 Defn 12**: said "$\St'$ satisfies C1--C4". C5 was added in a later
  revision; updated to C1--C5.
- **§12 Invariant 1**: said the post-transition state is valid "(C1--C4)";
  updated to C1--C5 and added the implementation citation
  (`fluidft.planner.Planner.plan`'s post-transition gate).

## Underspecified parts deliberately left out of v1

- **`Bypass` at >1 step**: §6.6 explicitly forbids this. The implementation
  rejects a second Bypass on the same device by raising in `Bypass.is_valid`.
- **`Preempt(d, Δt)`**: the event is defined and parses through the planner,
  but the only observed planner action is to schedule a Swap or DropUnit at
  $t = \text{now} + \Delta t$. We did not implement a separate "scheduled
  transition" queue; the planner is invoked at the deadline.

## Symbols used in spec but not in code

None. Every symbol that appears in a definition box, theorem, or invariant
in `main.tex` has a corresponding object in `fluidft.*`.

## Edge cases discovered while implementing

1. `Shrink` on a Replicated axis with $k' = 0$ is rejected by both the
   inference rule ($k' \geq \P.\mathit{min}(a) \geq 1$) and by C3 (an empty
   axis cannot be live). Both checks are present.
2. `DropUnit` on the only DP unit (size 1 → 0) is rejected by the same
   minimum-size check; the planner falls back to `CheckpointFallback`.
   Verified by `test_fault_injection_harness.py::test_sequential_multi_fault_dp_axis_drains_to_size_one`.
3. Cross-mesh redistribute requires the dropped ranks to participate in
   the source-mesh allgather **before** the rank-loss `split_group` call,
   otherwise the survivors hang waiting for their contributions. This
   ordering is encoded in `examples/tp_shrink.py` and documented in the
   patches README.
4. `dist.destroy_process_group()` on the default PG hangs when at least
   one rank in the original world has already exited. `examples/pp_repartition.py`
   uses `os._exit(0)` in the worker after a `Queue.close()` /
   `join_thread()` flush, instead of relying on `destroy_process_group`.
5. **Grow on Sharded axes requires a bridge process group.** When the
   target mesh contains ranks not in the source (the canonical post-`Join`
   scenario), no on-mesh collective can move the data: the source ranks
   don't share a PG with the new ranks. The patched
   `_fluidft_grow_redistribute` in `torch.distributed.tensor._redistribute`
   (see `fluidft/patches/0002-cross-mesh-redistribute.patch`) takes a
   `bridge_pg` spanning $\text{source} \cup \text{target}$ and a publisher
   rank, and runs an `allgather`-on-source + `broadcast`-on-bridge to
   ship the full tensor to the new ranks for local re-sharding.
   `fluidft.ops.bridge_pg` is the user-visible context manager.
6. **NCCL `split_group` non-blocking lazy init defeats simple PG caching
   on T4.** `PgCache.precompute_dp_leave_one_out` builds N leave-one-out
   subgroups upfront, but the *first collective* on each freshly-split PG
   pays a per-group bind cost (~70 ms on NCCL 2.28 / T4). Pre-building
   the handle hides only the split itself, not the bind. See
   `NCCL_INVESTIGATION.md` and `examples/bench_split_group.py`.
