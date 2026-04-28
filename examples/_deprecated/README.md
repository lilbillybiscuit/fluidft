# Deprecated examples

These demos predate the Transition Calculus refactor. They use the
low-level hand-plumbed API (direct calls to `quiesce`, `rebuild_groups`,
`planner.plan(...)`, and raw `session.state = ...` assignment) rather
than the new `Session` + `Backend` contract.

They are kept because:

1. They are the original empirical evidence that the reference
   implementation works end-to-end on 8×T4 for DP / TP / PP / grow /
   multi-fault / swap / long-run scenarios. The new-API demos in
   `pytorch/` reproduce the same scenarios but are shorter because they
   do not repeat the plumbing by hand.
2. They show what using the library looked like *before* the Backend
   ABC closed over the Session/boundary contract. If you want to
   understand why the paradigm refactor was worth doing, read a file
   here alongside its `pytorch/` counterpart.

| Deprecated | Successor | Scenario |
|---|---|---|
| `dp_only.py` | `pytorch/01_dp_drop.py` | DP=8 → 7 via DropUnit |
| `dp_grow.py` | `pytorch/02_dp_grow.py` | DP=3 → 4 via Grow |
| `tp_shrink.py` | `pytorch/03_tp_shrink.py` | TP=4 → 2 via Shrink |
| `pp_repartition.py` | `pytorch/04_pp_repartition.py` | PP=4 → 3 via Shrink on Staged |
| `rl_boundaries.py` | `pytorch/05_rl_boundaries.py` | Nested boundaries for RL |
| `dp_multi_fault.py` | *(no direct successor)* | Two sequential DP faults |
| `swap_2d_runtime.py` | *(no direct successor)* | Live Swap with spare pool |
| `long_run_tb.py` | *(no direct successor)* | Long run with TB logging |

Files without direct successors are still internally consistent; they
just haven't been rewritten on top of the Backend ABC yet. They work
with the current `fluidft.backend.torch` imports because the refactor
script updated their import paths.

**Do not extend these.** New work should target the `pytorch/` and
`jax/` directories.
