# fluidft — Fluid Resilience

A grammar-driven fault-tolerance framework for distributed PyTorch training, implementing the specification in `../grammar/main.tex`.

## What it is

Most existing fault tolerance for distributed training is restart-based (NVRx, Ray, vanilla `torchrun`). The few in-memory recovery systems (TorchFT) handle only the data-parallel axis. This library implements a **typed-axis grammar** of seven transition operators (`Shrink`, `Grow`, `DropUnit`, `Rebalance`, `Swap`, `Bypass`, `CheckpointFallback`) that compose with the three axis types (`Replicated`, `Sharded`, `Staged`) to express recovery for any combination of DP / TP / FSDP / PP — without going through a checkpoint roundtrip whenever an in-memory recovery path exists.

## Status

Research code under active development. Targeted at the 8x T4 test configuration described in the implementation plan.

| Phase | Scope | Status |
|---|---|---|
| P1 | Skeleton, validity (C1..C5), event source | In progress |
| P2 | Replicated axis: DropUnit, Grow, Rebalance, Bypass, Swap, CkptFallback + ncclCommSplit fast PG rebuild | Pending |
| P3 | Sharded axis: Shrink/Grow on TP/FSDP + cross-mesh DTensor.redistribute | Pending |
| P4 | Staged axis: Shrink on PP via dynamic stage redistribution | Pending |
| P5 | Baselines (NVRx, TorchFT) + benchmarks | Pending |

## Layout

```
fluidft/
├── fluidft/         # the package
│   ├── objects.py   # Device, Tensor, Placement, TypedDeviceMesh, Layout
│   ├── axes/        # AxisType protocol + Replicated/Sharded/Staged
│   ├── state.py     # TrainingState + C1..C5 validity checks
│   ├── events.py    # Loss, NodeLoss, Degrade, Join, Preempt
│   ├── transitions/ # the seven transitions
│   ├── ops.py       # Quiesce, RebuildGroups, Redistribute, MigrateOpt, ...
│   ├── optimizer.py # AdamW state + reshard/reset/rescale rules
│   ├── boundary.py  # Session, Boundary, Propagate
│   ├── policy.py    # Policy, AxisPolicy
│   ├── planner.py   # the Plan() algorithm
│   ├── cost.py      # T_trans + T_steady + W_lost analytical model
│   ├── detector.py  # NVRx adapter
│   ├── pg.py        # reconfigurable process group
│   └── ddp_hook.py  # weighted_allreduce_hook
├── patches/         # PyTorch patches (cross-mesh redistribute, ncclCommSplit, ...)
├── examples/
└── tests/
```

## Install

```bash
pip install -e .
pip install -e .[test]   # with test deps
```

## Quickstart

```python
import torch
import fluidft as flft

# Build a typed mesh (DP=4 over Replicated axis; TP=2 over Sharded axis).
mesh = flft.init_typed_mesh(
    "cuda",
    mesh_shape=(4, 2),
    mesh_dim_names=("dp", "tp"),
    mesh_dim_types=(flft.Replicated(), flft.Sharded()),
)

# Wrap a training session.
with flft.Session(mesh, policy=flft.Policy.default()) as sess:
    for batch in dataloader:
        with sess.boundary("step"):
            loss = model(batch).backward()
            optimizer.step()
            optimizer.zero_grad()
```

When a fault is detected (heartbeat timeout, NCCL error, straggler), the session walks the boundary stack and applies the cheapest feasible transition automatically.

## License

MIT.
