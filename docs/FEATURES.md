--
# FluidFT Feature Reference

This is the canonical, top-to-bottom reference for every user-facing feature in
`fluidft`. It mirrors the public API exported by `fluidft/__init__.py` and is
grouped by subsystem. For every feature it tells you: **what it is**, **when to
use it**, **the exact public symbol(s) involved**, **a minimal example**, and
**which test(s) cover it**.

If you want the conceptual story behind these features, see:

- `docs/architecture.md` — one-page overview
- `docs/architecture/recovery_layout_compiler.md` — planner/compiler model
- `docs/architecture/control_plane_agent.md` — phase-1 agent design
- `docs/architecture/framework_integrated_recovery.md` — backend integration
- `docs/recovery_syntax.md` — IR grammar
- `docs/invariants.md` — global invariants the system upholds

> Versioning: this document tracks the `fluidft` 0.1 series. Public symbols are
> listed in `fluidft/__init__.py::__all__` (242 entries today).

---

## Table of contents

1. [Session: `flft.session(...)`](#1-session)
2. [Layout state model](#2-layout-state-model)
3. [Resource events](#3-resource-events)
4. [Realizations: DP / TP / PP / CP / EP / FSDP / HSDP](#4-realizations)
5. [Recovery policy](#5-recovery-policy)
6. [Planner / RecoverySolver](#6-planner--recoverysolver)
7. [Transition IR & RecoveryPlan](#7-transition-ir--recoveryplan)
8. [Transactional executor](#8-transactional-executor)
9. [Control plane (Phase-1 agent + aggregator)](#9-control-plane)
10. [Runtime services (coordinator, agent, etcd-backed log)](#10-runtime-services)
11. [PyTorch backend adapter](#11-pytorch-backend-adapter)
12. [Cross-mesh DTensor redistribute (shrink / grow / swap)](#12-cross-mesh-dtensor-redistribute)
13. [Spare-pool launcher (live grow)](#13-spare-pool-launcher)
14. [Pipeline-parallel migration](#14-pipeline-parallel-migration)
15. [Distributed Checkpoint (DCP) fallback](#15-dcp-fallback)
16. [Weighted DDP & data-parallel sampler](#16-weighted-ddp--sampler)
17. [Boundary observability](#17-boundary-observability)
18. [Baselines (NVRx, TorchFT)](#18-baselines)
19. [Simulation harness](#19-simulation-harness)
20. [CLI: `fluidctl`, `fluidrun`, `fluid-coordinator`, `fluid-aggregator`, `fluidft-agent`](#20-cli)

---

## 1. Session

**Symbols.** `fluidft.session(...) -> FluidSession`, `fluidft.FluidSession`.

`session(...)` is the one-line entry point. It builds a `FluidSession` that
owns: a `LayoutState`, a `RecoverySolver`, an optional `ControlPlane`, and a
(lazy) PyTorch backend adapter. It can also auto-spawn the rank `fluidft-agent`
process and rank-0's bootstrap aggregator when `control="auto"`.

```python
import fluidft as flft

with flft.session(
    job_name="qwen-spider-sft",
    control="auto",                 # spawn rank agent + bootstrap on rank 0
    control_store="auto-etcd",      # use etcd if a binary is on PATH, else memory
) as sess:
    sess.attach_model(model)
    sess.attach_optimizer(optim)
    for batch in loader:
        loss = step(batch)
        sess.boundary("step", global_step=sess.global_step)
        sess.global_step += 1
```

Important attributes/methods:

| Symbol | What it does |
| ------ | ------------ |
| `sess.policy` | Active `RecoveryPolicy` (admission, preservation, objective, propagation, fallback). |
| `sess.state` | Current `LayoutState` (the recoverable layout). |
| `sess.solver` | The `RecoverySolver` instance (recompute via `sess.recover(events)`). |
| `sess.control_plane` | `ControlPlane` facade. `None` if `control="off"`. |
| `sess.boundary(name, **kw)` | Record an observable boundary (loss, step, eval). |
| `sess.attach_model(model)` / `attach_optimizer(opt)` | Register the runtime objects the executor mutates during recovery. |
| `sess.rebuild_local_modules(callback)` | User hook executed when the IR emits `REBUILD_LOCAL_MODULES`. |
| `sess.is_spare()` | True if this rank is currently a held spare. |
| `sess.recover(events)` | Run the planner against a `tuple[ResourceEvent]` and return a `RecoveryDecision`. |

**Tests.** `tests/fluidft/integration/test_transaction_protocol.py`,
`tests/fluidft/unit/test_control_plane_agent.py`, the `fluidft_seam` demos.

---

## 2. Layout state model

The `LayoutState` is the *recoverable* layout: a device graph, organization
into a multi-axis mesh, parallelism realizations, state regions and their
ownership / recovery sources, process-group registry, checkpoint registry,
policy, and an epoch counter.

**Symbols.** `LayoutState`, `Device`, `DeviceState`, `TopologyGraph`,
`Organization`, `MeshSpec`, `AxisSpec`, `Axis`, `AxisCollection`,
`RealizationSpec`, `StateRegion`, `RegionKind`, `OwnershipTable`, `SourceTable`,
`RecoverySource`, `Shard`, `Replicate`, `Partial`, `ShardIdentity`, `ShardMap`,
`ShardTransfer`, `ShardTransferPlan`, `ProcessGroupRegistry`,
`ProcessGroupSpec`, `CheckpointRegistry`, `CheckpointRecord`,
`CheckpointStatus`, `Degraded`, `simple_dp_state`.

```python
state = flft.simple_dp_state(world_size=8, model_bytes=14_000_000_000)
```

Or build it explicitly:

```python
mesh = flft.MeshSpec(axes=(
    flft.AxisSpec(name="dp", degree=2),
    flft.AxisSpec(name="pp", degree=2),
    flft.AxisSpec(name="tp", degree=2),
))
state = flft.LayoutState(
    devices={f"d{i}": flft.Device(id=f"d{i}", node_id=f"n{i//8}") for i in range(8)},
    organization=flft.Organization(mesh=mesh),
    realizations=(...),
    regions=(...),
    ownership=flft.OwnershipTable(...),
    sources=flft.SourceTable(...),
    process_groups=flft.ProcessGroupRegistry(...),
    checkpoints=flft.CheckpointRegistry(...),
    policy=flft.RecoveryPolicy(),
    epoch=0,
)
```

**Tests.** `tests/fluidft/unit/test_policy_and_layout.py`,
`tests/fluidft/unit/test_solver_layout_valid.py`.

---

## 3. Resource events

Every recovery is triggered by a tuple of `ResourceEvent`s. The planner
canonicalizes them, then asks each realization to propose target layouts.

**Symbols.** `ResourceEvent`, `EventKind`, `canonicalize_events`.

```python
events = (
    flft.ResourceEvent(kind=flft.EventKind.LOSS, subjects=("d3",)),
    flft.ResourceEvent(kind=flft.EventKind.JOIN, subjects=("d8",)),
)
events = flft.canonicalize_events(events)
decision = sess.recover(events)
```

Supported kinds (excerpt): `LOSS`, `JOIN`, `DEGRADE`, `NODE_LOSS`,
`AXIS_FAILURE`, `PREEMPT`, `STRAGGLER`. Subject IDs reference `Device.id`.

**Tests.** `tests/fluidft/unit/test_solver_canonicalize_events.py`.

---

## 4. Realizations

Realizations are the per-axis "what does this dimension mean" plugin. Each one
exposes `propose(state, events, policy) -> tuple[TargetLayout, ...]`.

| Symbol | Axis kind | What it knows how to do |
| ------ | --------- | ----------------------- |
| `DataParallel` | `dp` | Drop / weighted-rebalance / spare-swap of DP replicas. |
| `TensorParallel` | `tp` | Reduced-TP (NTP-style), reshard to a smaller TP group, swap-spare. |
| `TensorParallelRealization` | `tp` | Lower-level TP with explicit `BUILD_PER_REPLICA_TP_GROUP` ops. |
| `PipelineParallel` | `pp` | Layer migration, schedule rebuild, stage repartition. |
| `ContextParallel` | `cp` | Sequence-axis re-shard (advisory in v0.1; lowers to checkpoint when no backend support). |
| `ExpertParallel` | `ep` | Expert re-balance / expert drop. |
| `FSDPParallel` / `HSDPParallel` | `fsdp` | Param/grad/optim re-shard inside an FSDP group; HSDP combines FSDP intra-node with DP inter-node. |

**Examples.** `examples/pytorch/12_dp_tp_demo.py`.

**Tests.** `tests/fluidft/unit/test_pipeline_parallel.py`,
`tests/fluidft/unit/test_solver_layout_valid.py`,
`tests/fluidft_seam/test_dtensor_redistribute_real.py`.

---

## 5. Recovery policy

The user policy defines what recoveries are *legal* and *preferred*. The
solver multiplies admissible target layouts by a cost-weighted objective.

**Symbols.** `RecoveryPolicy`, `AdmissionPolicy`, `AdmissionMode`,
`BundleAdmission`, `Preservation`, `PreservationMode`, `PropagationPolicy`,
`PropagationMode`, `ObjectiveWeights`, `Minimize`, `FallbackPolicy`,
`LatestCommittedCheckpoint`, `PreferLocalThenScopedThenCohort`, `Allow`,
`Exact`, `Replayable`, `Recompute`, `RepairKind`.

```python
policy = flft.RecoveryPolicy(
    preservation=(flft.Exact("model"), flft.Exact("optimizer"),
                  flft.Replayable("dataloader"), flft.Recompute("activation_cache")),
    admission=flft.AdmissionPolicy(mode=flft.AdmissionMode.MATCH_TYPE),
    propagation=flft.PreferLocalThenScopedThenCohort(),
    objective=flft.Minimize(rollback=200, lost_capacity=20, recovery_time=1),
    fallback=flft.LatestCommittedCheckpoint(),
    allow=(flft.RepairKind.RESHARD, flft.RepairKind.SWAP_SPARE,
           flft.RepairKind.REBALANCE_WORK),
)
```

YAML loading is supported via `RecoveryPolicy.from_yaml(path)` (used by
`examples/qwen_1_5b/policy.yaml`).

**Tests.** `tests/fluidft/unit/test_policy_and_layout.py`.

---

## 6. Planner / RecoverySolver

The planner is the heart of FluidFT: it ingests events, asks every
realization for candidate layouts, runs **state-availability checking** (hard
safety) and **memory-fits checking**, applies the **policy admission filter**,
scores each candidate against the user objective, and returns the lowest-cost
winner together with a transition IR program.

**Symbols.** `RecoverySolver`, `RecoveryDecision`, `recover(state, events, policy)`,
`canonicalize_events`.

```python
solver = flft.RecoverySolver(policy=policy)
decision = solver.solve(state, events)
print(decision.action, decision.cost.score)
print([op.kind for op in decision.plan.ops])
```

Or via the convenience function:

```python
decision = flft.recover(state, events, policy=policy)
```

Returned `RecoveryDecision` exposes: `.target_state`, `.plan: RecoveryPlan`,
`.action`, `.certificate`, `.cost: CostEstimate`, `.alternatives`,
`.explanation`.

**Tests.**

- `tests/fluidft/unit/test_solver_layout_valid.py` — geometric validity
- `tests/fluidft/unit/test_solver_optimizer_coherent.py` — optimizer-state coherence
- `tests/fluidft/unit/test_solver_memory_fits.py` — memory-fits check
- `tests/fluidft/unit/test_solver_canonicalize_events.py` — event canonicalization
- `tests/fluidft/unit/test_solver_transactional.py` — transactional plan shape

---

## 7. Transition IR & RecoveryPlan

The planner emits a small, typed instruction set that backends execute.

**Symbols.** `TransitionIROp`, `OpKind`, `RecoveryPlan`, `PlanState`,
`CostEstimate`, `Certificate`, `CertificateItem`.

`OpKind` (full list, alphabetised within categories):

- *Membership / lease*: `MARK_FAILED`, `MARK_DEGRADED`, `LEASE_DEVICES`,
  `LEASE_SPARE`, `ADMIT_UNIT`, `HOLD_SPARE`.
- *Quiesce / boundary*: `QUIESCE`, `ABORT_BOUNDARY`, `RESTORE_BOUNDARY`.
- *State movement*: `COPY_REGION`, `COPY_SHARD_FROM_PEER`,
  `REPARTITION_REGION`, `REBIND_REGION`.
- *Topology / groups*: `REBUILD_GROUP`, `BUILD_PER_REPLICA_TP_GROUP`,
  `BUILD_DEVICE_MESH`, `RESHARD_DTENSOR`, `REBUILD_LOCAL_MODULES`,
  `VALIDATE_SHARD_MAP`.
- *Distributed reducer / sampler*: `INSTALL_DDP_HOOK`,
  `INSTALL_LOGICAL_REDUCER`, `UPDATE_SAMPLER_WEIGHTS`.
- *Pipeline*: `MIGRATE_PP_LAYERS`, `REBUILD_PIPELINE_SCHEDULE`,
  `UPDATE_PIPELINE_RANKS`.
- *Checkpoint fallback*: `LOAD_CHECKPOINT`, `WAIT_CHECKPOINT_COMMIT`.
- *Lifecycle*: `COMMIT_EPOCH`, `FAIL_CLOSED`, `EXIT_FOR_RESTART`.

`PlanState` is the lifecycle: `DRAFT → PREPARED → STAGED → COMMITTING →
COMMITTED` (or `→ ABORTED / FAILED`). Transitions are validated by
`RecoveryPlan.transition()`.

A `Certificate` is a bundle of `CertificateItem` proofs that the plan satisfies
each invariant the solver promised (e.g. *every state region has a recovery
source on the target layout*). The executor calls `plan.certificate.require()`
before running anything.

**Tests.** `tests/fluidft/unit/test_executor_handlers.py` covers every
op kind dispatched today.

---

## 8. Transactional executor

`RecoveryPlanExecutor` runs the IR against a real session. It walks
`PREPARED → STAGED → COMMITTING → COMMITTED`, captures undo records into a
`StagingArea`, and on any failure walks the `compensating_op` chain backwards
to roll back. After a successful commit, all staging entries are released.

**Symbols.** `RecoveryPlanExecutor`, `ExecutedOp`, `RecoveryExecutionRecord`.

```python
executor = flft.RecoveryPlanExecutor(session=sess, allow_exit=False)
record = executor.execute(decision.plan)
assert record.committed
for op in record.ops:
    print(op.kind, op.status)
```

`allow_exit=True` lets the executor honor `EXIT_FOR_RESTART`; tests and
notebooks default to `False` so the host process is preserved.

**Tests.**

- `tests/fluidft/unit/test_executor_handlers.py` — per-op dispatch
- `tests/fluidft/integration/test_transaction_protocol.py` — full
  prepare/stage/commit/abort flow with induced failure → compensation

---

## 9. Control plane

The Phase-1 control plane is a per-rank `fluidft-agent` over a Unix socket,
backed by a rank-0 `BootstrapAggregator`. The trainer always sees the
`ControlPlane` facade (`fluidft.control.plane.ControlPlane`); the transport is
hidden.

**Symbols.** `ControlPlane` (Protocol), `NoopControlPlane`, `LocalAgentControlPlane`,
plus the runtime entry points `WorkerAgent`, `RankControlAgent`,
`ManagedWorker`, `Heartbeat`, `BootstrapAggregator`, and the wire-protocol types
in `fluidft.control.protocol` (`RecoveryProposal`, `BoundaryPhase`, `LayoutPlan`,
`RecoveryEvent`).

Operations exposed by the facade:

```python
control = sess.control_plane
control.event("loss_seen", step=42, loss=2.31)
control.heartbeat(rank=0, step=42)
control.submit_plan(plan_id="p1", base_log_seq=..., events_covered=[...],
                    target_layout_summary={...}, certificate={...},
                    cost={"score": 0.0}, runtime_steps=[...])
control.ack_plan("p1", action="stage")
control.ack_plan("p1", action="commit")
for cmd in control.stream_commands(rank=0, after_seq=0):
    handle(cmd)
```

**Backing store.** `control_store` selects how the log is persisted:
`"memory"` (default), `"auto-etcd"` (start an embedded etcd quorum across the
ranks selected by `select_etcd_member_ranks`), or `"external-etcd"` (use a
pre-provisioned cluster).

**Tests.** `tests/fluidft/unit/test_control_plane_agent.py` (24 cases:
event delivery, replay cursor, plan ack, command stream, membership view).

**Demo.** `examples/control_plane_agent/demo.py`.

---

## 10. Runtime services

Beneath the control plane sit several long-running services that are also
exposed as console entry points by the package:

| Service | Module | CLI | Role |
| ------- | ------ | --- | ---- |
| Coordinator | `fluidft.runtime.coordinator` | `fluid-coordinator` | Hosts the legacy HTTP planner endpoint used by `fluidrun`. |
| Bootstrap aggregator | `fluidft.runtime.aggregator` | `fluid-aggregator` | Rank-0 fan-in for events; persists the control log; streams commands. |
| Rank agent | `fluidft.runtime.agent` | `fluidft-agent` | Per-rank Unix-socket HTTP gateway (`/v1/events`, `/v1/commands`, `/v1/membership`, `/healthz`). |
| Control store | `fluidft.runtime.control_store` | (library) | etcd discovery / quorum selection / member start. |
| Log replay | `fluidft.runtime.log_etcd` | (library) | etcd-backed CAS append + replay cursor. |
| Staging area | `fluidft.runtime.staging` | (library) | Per-op undo records used by the executor. |

`fluidft.runtime.__init__` re-exports `Coordinator`, `BootstrapAggregator`,
`WorkerAgent`, `RankControlAgent`, `ManagedWorker`, `Heartbeat`, `EtcdMember`,
`select_etcd_member_ranks`, `RecoveryPlanExecutor`, `ExecutedOp`,
`RecoveryExecutionRecord`.

---

## 11. PyTorch backend adapter

The PyTorch adapter is the executable backend behind `OpKind.*`. It owns
DTensor placements, NCCL process groups, the DDP comm-hook for weighted
all-reduce, the heterogeneous-TP and DTensor-TP code paths, and the DCP
checkpoint manager.

**Symbols.** `PyTorchBackendAdapter`, `ProcessGroupManager`,
`DCPCheckpointManager`, `WeightedDDPState`, `install_weighted_hook`,
`weighted_allreduce_hook`, `FluidDistributedSampler`.

```python
adapter = flft.PyTorchBackendAdapter()
sess = flft.session(backend=adapter, ...)
```

The adapter advertises a feature set; the planner only emits ops the adapter
declared support for. Anything not realisable lowers to a checkpoint restore
through `LOAD_CHECKPOINT` + `WAIT_CHECKPOINT_COMMIT`.

---

## 12. Cross-mesh DTensor redistribute

This is the in-place patch to PyTorch's `_redistribute.py` that lets a DTensor
flow between meshes whose rank sets differ. Three cases are supported, all
NCCL-validated on 8 GPUs:

| Case | Source mesh | Target mesh | Algorithm |
| ---- | ----------- | ----------- | --------- |
| **shrink** | `[0,1,2,3]` | `[0,1,2]` | one `allgather` on source + local slice |
| **grow** | `[0,1,2,3]` | `[0,1,2,3,4]` | one `allgather` on source + one `broadcast` over the user-supplied bridge PG (source ∪ target) |
| **swap** | `[0,1,2,3]` | `[0,1,2,4]` | a special case of grow where the dropped rank is replaced by a spare |

The patch lives in `fluidft/patches/torch_*.patch` and is applied by the
vendor build. Userland exposes the bridge-PG via a context manager:

```python
from fluidft.ops import bridge_pg
with bridge_pg(provider=lambda src, dst: build_pg(src | dst)):
    new_dt = old_dt.redistribute(target_mesh, target_placements)
```

**Tests.**

- `tests/fluidft_seam/test_dtensor_redistribute_real.py` — real NCCL on 9
  ranks, validates 4 cases (shrink / grow / swap / 2D-TP-swap), all 9/9 OK.
- `tests/fluidft_seam/test_cross_mesh_redistribute.py` — algorithmic
  reference test against stock torch.
- `tests/fluidft_seam/test_dtensor_redistribute_nccl.py` — focused NCCL
  shapes coverage.

---

## 13. Spare-pool launcher

`SparePoolLauncher` spawns `N_MAX` worker processes up front; only
`n_initial_active` join the initial collective. The supervisor sends
`JoinRequest` / `DropRequest` / `StopRequest` over a `multiprocessing.Queue`,
and each worker's `RoleArbiter` issues the matching `dist.new_group` to switch
its active subgroup or build a temporary bridge PG. This is what makes the
"DP=4 → 3 → 4 with bridge-PG state broadcast" example cheap.

**Examples.** `examples/_deprecated/dp_grow.py`,
`tests/fluidft_seam/demo_live_recovery.py`.

The launcher is also wrapped by the `fluidrun` console script when you want a
stand-alone launcher for ad-hoc scripts (`fluidrun --nproc-per-node 4 --
python my_train.py`).

---

## 14. Pipeline-parallel migration

When a pipeline-parallel rank fails, the planner can emit `MIGRATE_PP_LAYERS`,
`REBUILD_PIPELINE_SCHEDULE`, `UPDATE_PIPELINE_RANKS`. The PyTorch backend
realises these via per-layer P2P transfers (`fluidft/backend/torch/pipeline.py`)
and a new schedule.

**Tests.** `tests/fluidft/unit/test_pipeline_parallel.py`,
`examples/pytorch/17_pp_recovery_sim.py`.

---

## 15. DCP fallback

If a target layout is not realisable as a live transition (for example, a
realisation does not support cross-mesh DTensor on this backend), the planner
lowers to a Distributed Checkpoint round-trip via
`fluidft.backend.pytorch.DCPCheckpointManager`. This is a hard guarantee: the
planner *will* return a recoverable plan in any case where the policy permits a
checkpoint restore.

**Tests.**
`tests/fluidft/unit/test_policy_and_layout.py::test_dcp_checkpoint_manager_uses_committed_dcp_restore`.

---

## 16. Weighted DDP & sampler

`WeightedDDPState` + `install_weighted_hook` install a custom DDP all-reduce
hook that scales each rank's gradient contribution by its current weight. This
is how a degraded replica continues to participate at reduced effective batch
without dropping out.

`FluidDistributedSampler` is a `DistributedSampler` drop-in that re-balances
shards across the surviving DP replicas after a `UPDATE_SAMPLER_WEIGHTS` op.

```python
flft.install_weighted_hook(model)
sampler = flft.FluidDistributedSampler(dataset)
```

---

## 17. Boundary observability

`Boundary` and `BoundarySnapshot` give you a structured way to pin
checkpoint-able / recoverable observation points (loss, eval, step). The
session collects them; the planner uses them to score `rollback` cost.

```python
sess.boundary("step", global_step=k, loss=float(loss))
```

---

## 18. Baselines

`fluidft.baselines.strategies` ships reference implementations of the two
SOTA baselines used in the comparative benchmarks:

- **NVIDIA Resiliency Extensions (NVRx)** — checkpoint-based restart,
  heartbeat / straggler detection.
- **Meta TorchFT** — drop-replica recovery using `dist.new_group`.

These power `examples/recovery_bench.py`, `examples/compare_all_frameworks.py`,
`examples/pytorch/15_dp_tp_fluidft_bench.py`,
`examples/pytorch/16_dp_tp_torchft_bench.py`, and the new
`benchmarks/qwen_spider_recovery.py` (see §"New Qwen 7B harness" below).

---

## 19. Simulation harness

`fluidft.sim.fake_dp_cluster(...)` fabricates a realistic `LayoutState` for
unit tests and planner experiments without touching a GPU. The companion
`fluidft.sim.planner_scenarios` module ships ~25 named scenarios used by the
property tests.

```python
state = flft.fake_dp_cluster(world_size=64, dp=8, tp=4, pp=2)
decision = flft.recover(state, events=(flft.ResourceEvent(kind="loss", subjects=("d3",)),))
```

---

## 20. CLI

| Console script | Module | Purpose |
| -------------- | ------ | ------- |
| `fluidctl` | `fluidft.cli.fluidctl:main` | Inspect/manage a running Fluid job (status, drop-rank, replay log, dump plan). |
| `fluidrun` | `fluidft.launcher.fluidrun:main` | Local elastic launcher: spawns coordinator + N workers; pipes their stdio. |
| `fluid-coordinator` | `fluidft.runtime.coordinator:main` | Standalone coordinator HTTP service. |
| `fluid-aggregator` | `fluidft.runtime.aggregator:main` | Standalone bootstrap aggregator. |
| `fluidft-agent` | `fluidft.runtime.agent:main` | Per-rank Unix-socket agent (auto-spawned by `session(control="auto")`). |

```bash
fluidrun --nproc-per-node 8 --job qwen-spider -- \
  python benchmarks/qwen_spider_recovery.py --tp 2 --pp 2 --dp 2
```

---

## Status matrix

| Subsystem | Unit tests | GPU/NCCL tests | Demo | Status |
| --------- | ---------- | -------------- | ---- | ------ |
| Session + Policy | `test_policy_and_layout` | — | — | ✅ |
| Planner / RLC | `test_solver_*` (5 files) | — | `examples/pytorch/18_recovery_layout_compiler_api.py` | ✅ |
| Transition IR / Plan lifecycle | `test_executor_handlers` | — | — | ✅ |
| Transactional executor | `test_solver_transactional`, `test_transaction_protocol` | — | — | ✅ |
| Control plane (agent + aggregator) | `test_control_plane_agent` | — | `examples/control_plane_agent/demo.py` | ✅ |
| etcd-backed control store | (smoke in `test_control_plane_agent`) | — | — | ✅ |
| DP realization + weighted DDP | `test_solver_*` | `tests/fluidft_seam/demo_live_recovery.py` | `examples/_deprecated/dp_only.py`, `dp_multi_fault.py`, `dp_grow.py` | ✅ |
| TP realization | `test_solver_*` | `test_dtensor_redistribute_real` | `examples/_deprecated/tp_shrink.py` | ✅ |
| PP realization | `test_pipeline_parallel` | (sweep) | `examples/_deprecated/pp_repartition.py` | ✅ |
| Cross-mesh DTensor redistribute | `test_cross_mesh_redistribute` | `test_dtensor_redistribute_real` (4/4 cases, 9/9 ranks) | `demo_live_recovery.py` | ✅ |
| Spare-pool launcher | — | `tests/integration/spare_pool_launcher` | `dp_grow.py` | ✅ |
| DCP fallback | `test_policy_and_layout` | — | — | ✅ |
| Boundary observability | (in `test_policy_and_layout`) | — | `examples/long_run_tb.py` | ✅ |
| Qwen 7B + Spider end-to-end | — | `benchmarks/qwen_spider_recovery.py` | `benchmarks/qwen_spider_recovery.py` | ✅ (new) |

Last verified: see `benchmarks/qwen_spider_recovery_results/` for the latest
auto-generated run summary.
