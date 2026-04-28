# Fluid-RLC: Recovery Layout Compiler

FluidFT now has a compiler-facing recovery API in `fluidft.recovery`.

The core problem is:

```text
Recover(S, F, P) -> (L', G', mu, certificate)
```

where `S` is the current runtime state, `F` is a fault batch, `P` is the
recovery policy, `L'` is the recovered layout, `G'` is the recovered process
group structure, `mu` is the migration plan, and `certificate` explains why the
plan is safe.

The user-facing code is intentionally declarative:

```python
import fluidft as fluid

policy = fluid.recovery(
    preserve=[
        fluid.Exact("params"),
        fluid.Exact("optimizer"),
        fluid.Replayable("rng"),
        fluid.Replayable("sampler"),
        fluid.Recompute("activations"),
    ],
    allow=[
        "swap",
        "drop_replica",
        "repartition_stage",
        "rebalance",
        "restore_checkpoint",
    ],
    objective=fluid.Minimize(
        rollback=100,
        lost_capacity=20,
        recovery_time=1,
        slowdown=10,
    ),
    min_replicas=2,
)
```

The runtime/compiler state keeps axis coordinates separate from runtime
semantics:

```python
spec = (
    fluid.parallelism("dp", "tp", "pp")
    .bind(fluid.data_parallel("dp"))
    .bind(fluid.tensor_parallel("tp"))
    .bind(fluid.pipeline_parallel("pp", state_source="dp_peer"))
)

runtime = fluid.RuntimeState(
    training=training_state,
    parallelism=spec,
    regions=[
        fluid.region("params", "params", sources=[fluid.source("dp_peer")]),
        fluid.region("optimizer", "optimizer", sources=[fluid.source("dp_peer")]),
    ],
)
```

Then a control plane or sidecar reports an external fault batch:

```python
decision = fluid.recover(runtime, fluid.FaultEvent.loss(5), policy=policy)
plan = decision.require()
```

## Algorithm

`RecoverySolver.recover` implements the compiler pipeline:

1. Canonicalize one event, an iterable of events, or a `FaultBatch`.
2. Ask each registered realization for target-layout candidates.
3. Validate each candidate's post-state with the existing transition-calculus
   checks.
4. Check policy admission, state-source availability, backend capabilities, and
   transactionality.
5. Score certified plans with `RecoveryObjective`.
6. Return the minimum-cost `MigrationPlan` plus a `RecoveryCertificate`.

The current default realizations are:

```text
DataParallelRealization
    swap, drop_replica, rebalance

PipelineParallelRealization
    exact-position repartition_stage using RepartitionStage

ShardedRealization
    checkpoint fallback for TP/CP/EP-style axes until backend lowering exists

CheckpointRealization
    final safe fallback
```

## Backend Honesty

Offline compile mode does not require backend capabilities. If a backend
capability record is supplied, unsupported live plans are rejected. For example,
stock PyTorch without survivor process-group rebuild support will reject a live
`drop_replica` candidate and can fall back to checkpoint restore.

This is deliberate. The compiler should never claim that arbitrary live TP/PP
resharding is executable in stock PyTorch/JAX when the backend cannot actually
rebuild the relevant runtime safely.

## Simple Training-Loop Shape

`fluid.session` is an identity wrapper by default, so existing PyTorch loops can
adopt the declarative boundary syntax without moving optimizer code into
FluidFT:

```python
with fluid.session(policy=policy, state=runtime) as sess:
    model, optimizer, dataloader = sess.prepare(model, optimizer, dataloader)

    for batch in sess.loader(dataloader):
        with sess.boundary("train_step"):
            loss = model(**batch).loss
            sess.backward(loss)
            sess.step(optimizer)
```

Real frameworks should deliver externally detected failures to `sess.recover`.
The default executor is conservative and records transition IR; backend-specific
executors can lower the same plan into PyTorch DDP, DTensor, DCP, TorchFT, NVRx,
or JAX/Orbax operations.
