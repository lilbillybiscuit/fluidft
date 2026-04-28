# Framework-Integrated Recovery Architecture

FluidFT remains the framework-neutral planner and control layer. PyTorch and
JAX integrations realize FluidFT transitions against framework-native runtime
state: process groups, reducers, meshes, sharding metadata, compiled programs,
and optimizer state.

## Repository Layout

Framework forks live as sibling repositories, not vendored inside FluidFT:

```text
/vast/palmer/home.mccleary/bnq3/csproj/
  fluidft/
  pytorch-fluidft/
  jax-fluidft/
```

FluidFT owns the calculus, planner, coordinator, sidecars, and backend
contracts. The sibling forks own the minimum framework hooks needed to make the
contracts reliable.

## Recovery Contract

FluidFT tracks step execution with explicit boundary phases:

```text
READY -> FORWARD -> BACKWARD -> OPTIMIZER_STEP -> COMMITTED
```

If a failure occurs in `READY`, `FORWARD`, or `BACKWARD`, the current step is
discarded, the poisoned collective runtime is aborted, survivor membership is
rebuilt, layout transitions are applied, and the step is replayed or skipped
according to policy. The maximum committed-state loss target is less than one
step.

If a failure occurs during `OPTIMIZER_STEP`, recovery is unsafe unless the
framework adapter provides transactional optimizer semantics. Without that, the
runtime must use checkpoint fallback or mark the run unrecoverable.

FluidFT never attempts to salvage partially reduced gradients. Interrupted
DDP/NCCL buckets, JAX collectives, and in-flight work are transient state and
are discarded.

## Control Plane

The coordinator is the source of truth for membership, fault events, transition
decisions, and recovery log ordering. Sidecars own external process lifecycle:
kill, observe exit, and eventually restart. Training processes and framework
runtimes emit boundary phase and recovery events.

Current implementation:

- Trainers emit `boundary_phase` events for `ready`, `forward`, `backward`,
  `optimizer_step`, `committed`, and `recovering`.
- The coordinator stores per-rank phase state and marks only `ready` as
  externally kill-safe. `forward` and `backward` may be rollback-safe for a
  framework runtime, but they are not safe places for an external sidecar to
  kill a process unless the backend advertises mid-collective abort support.
- The external injector can pass `--wait-for-safe-boundary`. This now creates
  a recovery lease rather than directly committing a transition.
- A recovery lease requires all registered trainer ranks in the current
  membership epoch to acknowledge a kill-safe boundary before the coordinator
  emits a sidecar kill command.
- Trainer control clients pause only when the coordinator returns a lease
  action from a boundary report. Normal no-fault boundary reports still return
  immediately. The pause releases when the coordinator emits
  `recovery_requested`, so a surviving runtime rank can run the planner and
  submit the proposal.
- The coordinator never accepts a benchmark-provided transition as the source
  of truth. It records an observed failure, requests recovery from the runtime,
  and commits only a trainer-emitted `recovery_proposal`.
- DDP/NCCL exceptions observed in the FluidFT Qwen loop are reported as
  `RecoveryEvent` records before applying the committed transition.

The planned-fault event sequence is:

```text
fault_intent
recovery_lease_requested
boundary_phase + recovery_lease_ack  (for every required rank)
recovery_lease_granted
fault_injected
sidecar_command
trainer_killed
failure_observed
recovery_requested
recovery_proposal                  (from a surviving FluidFT runtime)
transition_committed
transition_applied                  (from surviving trainers)
```

This lease protocol is the first production seam. It prevents a benchmark
fault injector from conflating "I want a kill" with "the transition happened,"
and it gives survivor ranks a concrete place to pause outside collectives. The
runtime proposal is where FluidFT's planner chooses transitions such as
`DropUnit`, `Shrink`, or future resharding plans from the current logical state.

The coordinator does not perform framework collectives. Framework adapters own:

- aborting poisoned collective state;
- rebuilding survivor-only communication or mesh state;
- rolling back or replaying boundary snapshots;
- applying layout plans and optimizer-state migration;
- rebinding DDP/FSDP/DTensor/JAX execution state.

## Runtime Interfaces

`fluidft.backend.runtime` defines the stable seam:

- `BoundaryPhase`: phase of the current recoverable boundary.
- `RecoveryEvent`: structured framework-to-FluidFT recovery signal.
- `LayoutPlan`: transition-level mesh, tensor, optimizer, and collective plan.
- `FrameworkCapabilities`: backend/fork feature flags.
- `RecoveryRuntime`: protocol implemented by framework adapters.

These interfaces are intentionally framework-neutral. PyTorch and JAX imports
must stay inside their backend packages or framework forks.

## PyTorch Fork Source Map

Local clone:

```text
/vast/palmer/home.mccleary/bnq3/csproj/pytorch-fluidft
checked revision: 1f19af4
```

Initial PyTorch fork work should inspect and patch these files:

- DDP reducer allreduce issue/completion path:
  `torch/csrc/distributed/c10d/reducer.cpp`,
  `torch/csrc/distributed/c10d/reducer.hpp`.
- NCCL lifecycle and error handling:
  `torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp`,
  `torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp`.
- Python process-group creation and store semantics:
  `torch/distributed/distributed_c10d.py`.
- DTensor layout and resharding:
  `torch/distributed/tensor/device_mesh.py`,
  `torch/distributed/tensor/_redistribute.py`,
  `torch/distributed/tensor/_dtensor_spec.py`.
- FSDP state and optimizer hooks:
  `torch/distributed/fsdp/_fully_shard/`,
  `torch/distributed/fsdp/_optim_utils.py`,
  `torch/distributed/fsdp/_runtime_utils.py`.

The first PyTorch patch should surface failed DDP bucket work as a structured
recovery event and expose a supported process-group abort/rebind path. Layout
patches come after DP recovery is reliable.

Current fork spike adds no-op hook points at DDP bucket collective issue and
NCCL work exception throw sites. Those hooks are intentionally behavior-neutral
until they are wired to a FluidFT callback or telemetry bridge.

Wrapper-level FluidFT can handle planned DP DropUnit. Mid-collective recovery,
transparent DDP rebinding, and production resharding require fork hooks.

## JAX Fork Source Map

Local clone:

```text
/vast/palmer/home.mccleary/bnq3/csproj/jax-fluidft
checked revision: 90abfac
```

Initial JAX fork work should inspect and patch these files:

- Distributed runtime failure/membership reporting:
  `jax/_src/distributed.py`, `jax/distributed.py`,
  `jaxlib/xla_client.py`.
- Mesh and sharding metadata:
  `jax/_src/mesh.py`, `jax/_src/named_sharding.py`,
  `jax/_src/sharding.py`, `jax/_src/sharding_impls.py`.
- `jit`/`pjit` lowering, compilation, and cache invalidation:
  `jax/_src/pjit.py`, `jax/_src/interpreters/pxla.py`,
  `jax/_src/stages.py`, `jax/_src/compilation_cache.py`.
- Array movement and resharding:
  `jax/_src/api.py`, `jax/_src/dispatch.py`, `jax/_src/array.py`.

The first JAX patch should surface distributed runtime membership/failure
events and provide an explicit mesh-rebuild/recompile callback for FluidFT
layout plans. Array/optimizer PyTree migration follows that seam.

Current fork spike adds no-op distributed initialization/shutdown hooks in
`jax._src.fluidft_recovery`. These are observation seams only; mesh rebuild,
recompile, and array migration are not implemented in the fork yet.

The current JAX backend demonstrates replicated-axis mesh rebuild and recompile.
Production distributed crash recovery requires runtime hooks.

## NCCL Position

Do not fork NCCL first. Treat communicators as disposable:

```text
detect failure -> abort old communicator -> build survivor communicator
```

Fork NCCL only if PyTorch cannot provide reliable abort/error propagation,
survivor communicator creation, or failure detection at the required latency.

## Capability Tiers

1. Simulation backend: validates planner and state transitions.
2. Wrapper-level PyTorch/JAX demos: planned DP DropUnit and mesh rebuild.
3. PyTorch fork hooks: mid-collective abort, survivor groups, DDP rebind.
4. PyTorch layout hooks: DTensor/FSDP reshard and optimizer migration.
5. JAX fork hooks: distributed failure events, mesh rebuild, pjit recompile,
   array/optimizer reshard.
6. Optional NCCL hooks only if framework-level communicator control is
   insufficient.

## Acceptance Criteria

- FluidFT can express a layout transition without importing PyTorch or JAX.
- PyTorch and JAX backends declare accurate capabilities.
- Boundary-safe failures lose at most the current uncommitted step.
- Mid-collective recovery is specified as abort/rollback/replay, not partial
  gradient salvage.
- Framework fork source maps are validated against local sibling repos before
  writing patches.
