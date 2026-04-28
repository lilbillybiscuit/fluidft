# fluidft — The Transition Calculus

A PyTorch reference implementation of the Transition Calculus, a framework-neutral specification for fault-tolerant distributed training defined in `../grammar/main.tex`.

## The paradigm

A **training state** is a typed distributed object. A **fault event** is an observable perturbation of the cluster state. A **transition** is a morphism from one training state to another, admissible precisely when the target state satisfies a fixed set of validity invariants. Fault tolerance is the selection and application of a minimum-cost admissible transition in response to each event.

The role of the calculus is analogous to the role of processes in concurrent computation, or the π-calculus in the semantics of concurrency: a choice of primitive that frames which questions are natural. The generalization claim: *fault tolerance in distributed training is a typed transition calculus over a cluster-indexed family of valid placements.*

The name FluidFT captures the intuitive content: the training state flows into whichever devices are currently healthy, reshapes around faults, and expands when spare capacity joins. Fluid is the metaphor; the calculus is the substance.

## The four-layer specification

The calculus is specified in four layers. Each depends only on the layers above it and is independently extensible.

| Layer | Content | Framework dependence |
|---|---|---|
| **L1 — Placement Algebra** | Mesh, typed Axis, Tensor, Placement, Layout, TrainingState, C1–C5 | Neutral |
| **L2 — Observation** | ClusterState, Event functor, Detector, boundaries, snapshots | Neutral |
| **L3 — Transition Grammar** | Seven transitions, constraints, optimizer migration, planner, cost model | Neutral |
| **L4 — Execution Backend** | Backend interface, PyTorch reference, JAX proof-of-concept, simulation backend | Specific |

**Conformance contract:** L1 predicates are exact; L3 transitions preserve them; L4 backends do not weaken them. L2 observations may be approximate. The calculus is agnostic to SPMD versus controller dispatch — the reference backend chooses SPMD. The separation is enforced by a CI lint: modules implementing L1–L3 may not import `torch` or `jax`.

## Relationship to prior art

Prior fault-tolerance frameworks each handle a slice:

- **Restart-based** (NVRx, Ray, `torchrun`) — any fault, but wastes all in-memory state.
- **DP-elastic** (TorchFT, Varuna) — in-memory recovery, but only on the DP axis.
- **Offline-templated** (Oobleck, Bamboo) — pre-computed PP configurations, no TP/DP.

Each of these is expressible as a restriction of the Transition Calculus to a single transition on a single axis type. The generality claim is that the calculus admits future systems without specification changes.

## The seven transitions

| Transition | Effect | Latency |
|---|---|---|
| `Shrink(a, k', σ)` | Reduce axis `a` to size `k'` within scope `σ` | 200 ms – 12 s |
| `Grow(a, D_new, σ)` | Add devices to axis `a` within scope `σ` | 200 ms – 12 s |
| `DropUnit(a, pos)` | Remove a structural unit at position `pos` on Replicated axis `a` | ~200 ms |
| `Rebalance(a)` | Adjust work weights along axis `a` without changing membership | ~1 ms |
| `Swap(d, d_s)` | Replace failed device `d` with spare `d_s`, preserving layout | 1 – 6 s |
| `Bypass(d)` | Skip a degraded device's gradient for one step | < 1 ms |
| `CheckpointFallback` | Save, rebuild, reload — last resort | 50 – 200 s |

Generic over the three axis types (Replicated, Sharded, Staged); adding a new axis type (Expert Parallelism, Context Parallelism) requires implementing six methods and no grammar changes.

## Recovery syntax

The transition operators stay primitive.  Higher-level runtime behavior is
expressed as a serializable recovery rule, so the fault injector reports a fault
and the trainer/runtime proposes a plan:

```python
rule = (
    flft.on("rank_lost")
    .at("step")
    .choose(
        flft.drop_unit("dp", scope="local")
        .then(flft.park_spares(pool="warm"))
        .later(flft.admit_spares(pool="warm", mode="swap", axis="dp")),
        flft.swap(spare="$pool:warm").when("compatible_spare_ready"),
        flft.checkpoint_fallback(),
    )
)
```

This reads as: drop the failed DP unit now, keep unused compatible devices in a
warm spare pool, and admit one later by `Swap` at a future safe boundary.  See
`docs/recovery_syntax.md` for the full syntax and lowering rules.

## Status

Research code under active development.

### Paradigm refactor (complete)

| Layer | Status |
|---|---|
| L1 Placement Algebra (`compute/`) | Complete; 162 unit tests pass |
| L2 Observation (`observe/`) | Complete |
| L3 Transition Grammar (7 transitions × 3 axis types) | Complete |
| L4 Execution Backend (PyTorchBackend, JaxBackend, SimulationBackend) | Complete |
| CI lint: compute/ + observe/ forbid `torch`/`jax` imports | Complete |

### End-to-end demos verified on 8 × RTX 5080

| Demo | Scenario | Measured |
|---|---|---|
| `examples/pytorch/01_dp_drop.py` | TinyMLP, DP=8 → 7 | ~40–90 ms recovery |
| `examples/pytorch/02_dp_grow.py` | TinyMLP, DP=3 → 4 | via `Grow` + `broadcast_state` |
| `examples/pytorch/04_real_llm_dp_drop.py` | Qwen2.5-0.5B (290 tensors), DP=8 → 7 | ~87 ms p95 recovery |
| `examples/pytorch/05_qwen_finetune_gsm8k.py` | Qwen2.5-0.5B SFT on GSM8K, DP=8 → 7, real loss 1.97 → 0.0006 | ~122 ms recovery, 51 s wall clock |
| `examples/pytorch/06_qwen_cascade_8_to_4.py` | Qwen2.5-0.5B SFT, cascading failures DP=8→7→6→5→4, loss 2.05 → 0.0004 | 88 / 80 / 64 / 59 ms per drop, 56 s total |
| `examples/pytorch/07_qwen_session_driven.py` | **Same as 05 but using closed `session.deliver(event)` path** | **87.7 ms median recovery (1-line fault handling)** |
| `examples/jax/01_dp_drop.py` | pjit MLP, DP=8 → 7 on CUDA jaxlib | ~2 ms recovery |
| `examples/jax/02_dp_grow.py` | pjit MLP, DP=4 → 5 | ~256 ms (includes pjit recompile) |

### Earlier implementation milestones

| Phase | Scope | Status |
|---|---|---|
| P1 | Skeleton, validity (C1–C5), event source | Complete |
| P2 | Replicated axis: DropUnit, Grow, Rebalance, Bypass, Swap, CkptFallback + ncclCommSplit fast PG rebuild | Complete |
| P3 | Sharded axis: Shrink/Grow on TP/FSDP + cross-mesh DTensor.redistribute | Complete |
| P4 | Staged axis: Shrink on PP via dynamic stage redistribution | Complete |
| P5 | Baselines (NVRx, TorchFT) + benchmarks | In progress |

## Layout (target, post-refactor)

```
fluidft/
├── fluidft/
│   ├── compute/            # L1 + L3: framework-neutral specification
│   │   ├── objects.py      # Device, Tensor, Placement, TypedDeviceMesh, Layout
│   │   ├── axes/           # AxisType protocol + Replicated/Sharded/Staged
│   │   ├── state.py        # TrainingState + C1..C5
│   │   ├── transitions/    # the seven transitions
│   │   ├── planner.py      # Plan() algorithm
│   │   ├── cost.py         # analytical cost model
│   │   ├── policy.py       # Policy, AxisPolicy
│   │   └── optimizer.py    # reshard/reset/rescale migration rules
│   ├── observe/            # L2: observation
│   │   ├── events.py       # ClusterState event functor
│   │   ├── detector.py     # NVRx / heartbeat / straggler adapters
│   │   └── boundary.py     # Session, Boundary, Propagate
│   └── backend/            # L4: execution backends
│       ├── base.py         # Backend ABC
│       ├── torch/          # PyTorch reference backend
│       ├── jax/            # JAX proof-of-concept
│       └── sim/            # CPU simulation backend (for conformance tests)
├── patches/                # PyTorch patches (cross-mesh redistribute, ncclCommSplit)
├── examples/
└── tests/
    └── spec/               # conformance tests tagged with grammar sections
```

CI lint: modules in `compute/` and `observe/` must not import `torch`, `jax`, or anything from `backend/`. This is the mechanical enforcement of the conformance contract.

## Examples

Start here:

```
examples/
├── paradigm_tour.py          # zero-framework four-layer walkthrough
├── multiaxis_scenarios.py    # planner choice across DP×TP×PP scenarios
├── pytorch/                  # PyTorch series, paradigm-aligned
│   ├── 01_dp_drop.py
│   ├── 02_dp_grow.py
│   ├── 03_rl_boundaries.py
│   └── 04_real_llm_dp_drop.py   # Qwen2.5-0.5B, real NCCL
├── jax/                      # JAX POC series
│   ├── 01_dp_drop.py
│   ├── 02_dp_grow.py
│   └── 03_rl_boundaries.py
└── _deprecated/              # older hand-plumbed demos (see _deprecated/README.md)
```

Quickstart:

1. **`paradigm_tour.py`** — walks through the four layers without any framework dependencies (no torch, no jax). Shortest complete demonstration of what the calculus *is*.

   ```bash
   python examples/paradigm_tour.py
   ```

2. **`multiaxis_scenarios.py`** — same planner picks different transitions (DropUnit, Rebalance, Bypass, Shrink) depending on the event and the mesh configuration. Framework-free.

   ```bash
   python examples/multiaxis_scenarios.py
   ```

3. **`pytorch/04_real_llm_dp_drop.py`** — Qwen2.5-0.5B on 8 GPUs via NCCL. `state_from_module` auto-extracts 290 `TensorMeta` entries from the transformer; at step K rank 3 exits, survivors run the planner (which picks `DropUnit`), and the PyTorchBackend rebuilds the process group via `ncclCommSplit`. Median measured recovery ~87 ms.

   ```bash
   python examples/pytorch/04_real_llm_dp_drop.py --steps-before 4 --steps-after 4
   ```

4. **`jax/01_dp_drop.py`** — JAX mirror of the same scenario. Requires `pip install "jax[cuda12]"`.

   ```bash
   python examples/jax/01_dp_drop.py
   ```

See `examples/pytorch/README.md` and `examples/jax/README.md` for the full demo series and the scope of the JAX POC.

## Install

```bash
pip install -e .
pip install -e .[test]   # with test deps
```

## Quickstart

```python
import torch
import torch.distributed as dist
import fluidft as flft
from fluidft.backend.torch import PyTorchBackend, state_from_module

# Build a typed mesh (DP=4 over Replicated axis; TP=2 over Sharded axis).
mesh = flft.init_typed_mesh(
    "cuda",
    mesh_shape=(4, 2),
    mesh_dim_names=("dp", "tp"),
    mesh_dim_types=(flft.Replicated(), flft.Sharded()),
)

# Extract a TrainingState from the model, then wrap a training session.
state = state_from_module(model, mesh, optimizer=optimizer)
backend = PyTorchBackend(
    active_pg=dist.group.WORLD,
    active_ranks=list(range(dist.get_world_size())),
    active_world=dist.get_world_size(),
)
with flft.Session(state=state, backend=backend) as sess:
    for batch in dataloader:
        with sess.boundary("step"):
            loss = model(batch).backward()
            optimizer.step()
            optimizer.zero_grad()

            if detected_failed_rank is not None:
                sess.report_loss(rank=detected_failed_rank)
```

When a fault is detected (heartbeat timeout, NCCL error, straggler), the session walks the boundary stack and applies the cheapest feasible transition automatically.

## License

MIT.
