# FluidFT / Fluid-RLC

FluidFT is now implemented as **Fluid-RLC**, a recovery-layout compiler for
distributed ML. It is not a new training framework. The canonical path is:

```text
resource event batch
-> target layout enumeration
-> certificate checks
-> cost selection
-> transactional prepare/stage/commit or checkpoint restore
```

The old transition-calculus packages under `fluidft.compute`,
`fluidft.recovery`, and `fluidft.control` are deprecated research surfaces.
They remain importable for old experiments, but new code should use the
top-level `fluidft` API.

## Current Executable Scope

Implemented now:

- Canonical `LayoutState` with devices, mesh organization, realizations, state
  regions, ownership/sources, process groups, checkpoints, policy, and epoch.
- User policy API and YAML loader: `RecoveryPolicy`, `Allow`, `Exact`,
  `Replayable`, `Recompute`, `BundleAdmission`, `Minimize`.
- Mesh and placement builders: `MeshSpec("train").axes(dp=Axis(2))`, `Shard`,
  `Replicate`, and `Partial`.
- Target-layout planner with certificates for liveness, state availability,
  optimizer coherence, process-group ordering, policy, backend support,
  transactionality, checkpoint commit state, and epoch freshness.
- Executable PyTorch DDP MVP: weighted rebalance, bypass, sampler weights,
  checkpoint registry, coordinator, `fluidrun`, and `fluidctl`.
- Planning-only TP/PP/CP/EP realizations that lower complex reshapes to
  checkpoint restore unless a backend explicitly advertises live support.

Not claimed yet:

- Arbitrary live TP/PP/CP/EP reshaping.
- Safe live process-group surgery in stock PyTorch unless
  `live_group_rebuild` is explicitly enabled and tested.
- Production scheduler integration or replicated coordinator durability.

## Minimal API

```python
import fluidft as fluid

policy = fluid.RecoveryPolicy(
    preserve=[
        fluid.Exact("params"),
        fluid.Exact("optimizer"),
        fluid.Replayable("rng"),
        fluid.Replayable("sampler"),
        fluid.Recompute("activations"),
    ],
    allow=[
        fluid.Allow.RebalanceWork,
        fluid.Allow.BypassUnit,
        fluid.Allow.DropStructuralUnit,
        fluid.Allow.SwapSpare,
        fluid.Allow.Reshard,
        fluid.Allow.RestoreCheckpoint,
    ],
    admission=fluid.BundleAdmission(unit="replica"),
    propagation=fluid.PreferLocalThenScopedThenCohort(),
    objective=fluid.Minimize(rollback=100, lost_capacity=20, recovery_time=1),
)

mesh = fluid.MeshSpec("train").axes(dp=fluid.Axis(2))

with fluid.session(policy=policy, backend="pytorch") as sess:
    sess.register_mesh(mesh)
    sess.realize(fluid.DataParallel(axis="dp"))
    model, optimizer, scheduler, loader = sess.prepare_ddp(
        model=model,
        optimizer=optimizer,
        dataset=dataset,
        batch_size=32,
    )
    for batch in loader:
        with sess.boundary("train_step"):
            ...
        sess.maybe_async_checkpoint(every_steps=500)
```

## Local Acceptance Demo

Use the repo-local environment if available:

```bash
../.venv/bin/python -m fluidft.launcher.fluidrun \
  --nproc-per-node 2 \
  --job tiny-ddp \
  -- ../.venv/bin/python examples/tiny_ddp/train.py \
  --config examples/tiny_ddp/policy.yaml \
  --steps 20 \
  --checkpoint-every 10
```

Inspect or inject events from another shell:

```bash
fluidctl --job tiny-ddp status
fluidctl --job tiny-ddp inject degrade --rank 1 --alpha 0.5
fluidctl --job tiny-ddp checkpoint --id manual-1 --path /tmp/manual-1 --step 10
fluidctl --job tiny-ddp checkpoint --id manual-1 --commit
fluidctl --job tiny-ddp inject loss --rank 1
fluidctl --job tiny-ddp explain-plan --event '{"kind":"loss","rank":1}'
```

## Tests

```bash
../.venv/bin/python -m pytest tests/unit/test_fluid_rlc_v01.py
../.venv/bin/python -m compileall -q fluidft examples/tiny_ddp tests/unit/test_fluid_rlc_v01.py
```

The default `/usr/bin/python3` on this cluster may not include `torch` or
`pytest`; use `../.venv/bin/python` or install `.[test]` into a local
environment.
