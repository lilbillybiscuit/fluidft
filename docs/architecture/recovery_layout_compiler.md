# Recovery Layout Compiler

FluidFT's canonical implementation is now the Fluid-RLC path exposed from the
top-level `fluidft` package. The old `fluidft.compute`, `fluidft.recovery`, and
`fluidft.control` packages are deprecated research surfaces and are not the
source of truth for new runtime behavior.

## Contract

```text
Recover(LayoutState, ResourceEventBatch, RecoveryPolicy)
  -> RecoveryPlan(target LayoutState, TransitionIR, Certificate)
```

On each event batch, Fluid-RLC must either:

1. commit a certified recovery plan,
2. restore from the latest committed checkpoint, or
3. fail closed.

It must never continue execution in a structurally invalid layout.

## Canonical Pipeline

```text
canonicalize events
-> apply resource state changes
-> ask realization plugins for target layouts
-> certify liveness/state/memory/groups/policy/backend/transactionality
-> score certified plans
-> prepare/stage/commit or restart from checkpoint
```

The planner solves for target layouts, not hand-written fault handlers. DP
rebalance and bypass are executable in the PyTorch MVP. TP/PP/CP/EP candidates
are real planner objects, but complex live reshapes lower to checkpoint restore
unless a backend plugin declares and tests support.

## Runtime Shape

- `fluidft.api`: user session, boundary, and policy.
- `fluidft.core`: `LayoutState`, devices, meshes, regions, sources, groups,
  checkpoints, and events.
- `fluidft.realization`: DP executable realization plus planning-only TP/PP/CP/EP
  plugins.
- `fluidft.planner`: target-layout solver and certification.
- `fluidft.backend.pytorch`: DDP hook, variable-work sampler, DCP checkpoint
  manager, and PyTorch object registration.
- `fluidft.runtime`: coordinator, rank commands, lifecycle state, and
  heartbeats.
- `fluidft.launcher` / `fluidft.cli`: local launch and operator controls.

## First Acceptance Target

The first complete proof is local PyTorch DDP on CPU/gloo:

```bash
../.venv/bin/python -m fluidft.launcher.fluidrun \
  --nproc-per-node 2 \
  --job tiny-ddp \
  -- ../.venv/bin/python examples/tiny_ddp/train.py \
  --config examples/tiny_ddp/policy.yaml
```

This validates the coordinator, launcher, PyTorch registration, weighted hook,
sampler, boundary snapshots, checkpoint registry, and rank heartbeat path. Slurm
GPU validation is a later environment-specific proof, not the first acceptance
gate.
