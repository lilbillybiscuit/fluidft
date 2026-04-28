# FluidFT Recovery Syntax

FluidFT's primitive transition grammar is still the source of truth:
`DropUnit`, `Shrink`, `Grow`, `Swap`, `Rebalance`, `Bypass`, and
`CheckpointFallback`.  The recovery syntax is a small declarative layer above
those primitives.  It lets the control plane and benchmarks describe recovery
intent without hard-coding a transition string in the fault injector.

## Drop now, use spares later

This is the useful default when the current spare is not immediately worth
waiting for, or when the runtime wants to keep the surviving mesh moving and
admit capacity at a later safe boundary.

```python
import fluidft.compute as flft

rule = (
    flft.on("rank_lost")
    .at("step")
    .named("drop-park-admit")
    .choose(
        flft.drop_unit("dp", scope="local")
        .then(flft.park_spares(pool="warm"))
        .later(
            flft.admit_spares(pool="warm", mode="swap", axis="dp").when(
                "spare_ready"
            )
        ),
        flft.swap(spare="$pool:warm").when("compatible_spare_ready"),
        flft.checkpoint_fallback(),
    )
)
```

Meaning:

- `drop_unit("dp", scope="local")`: commit an immediate in-memory transition
  that removes the affected DP unit.
- `park_spares(pool="warm")`: mark eligible unused devices as spare capacity
  in the coordinator state instead of injecting them into the current epoch.
- `later(admit_spares(...))`: carry a future-epoch intent.  When a spare is
  ready and a boundary is reached, the runtime can lower it to `Swap` or `Grow`.
- `choose(...)`: ordered alternatives.  The first feasible choice wins; the
  checkpoint path remains the last resort.

The control-plane payload is JSON-friendly:

```python
proposal_plan = rule.as_recovery_plan()
```

The shape is:

```json
{
  "syntax": {
    "event": "rank_lost",
    "boundary": "step",
    "name": "drop-park-admit",
    "choices": [
      {
        "op": "drop_unit",
        "args": {"axis": "dp", "position": "$fault.position", "scope": "local"},
        "then": [{"op": "park_spares", "args": {"devices": "$eligible_spares", "pool": "warm", "state": "spare"}}],
        "later": [{"op": "admit_spares", "args": {"pool": "warm", "mode": "swap", "axis": "dp"}, "when": ["spare_ready"]}]
      }
    ]
  }
}
```

## Node-level syntax

For node failures, use the same pattern but express the failed unit at node
granularity:

```python
rule = flft.on("node_lost").choose(
    flft.drop_node(axis="dp")
    .then(flft.rebuild_groups(axes=("dp", "tp")))
    .later(flft.admit_spares(pool="warm", mode="grow", axis="dp")),
)
```

This keeps the important distinction explicit:

- `then(...)` steps belong to the current recovery epoch and must finish before
  the transition is considered applied.
- `later(...)` steps are persistent intent for a future membership epoch.

## Lowering rule

The syntax layer does not replace the existing planner.  Runtime adapters should
lower expressions as follows:

- `drop_unit` -> `DropUnit` or scoped `Shrink`, depending on axis type.
- `drop_node` -> one or more axis-local drops/shrinks chosen by the planner.
- `swap` -> `Swap` when a compatible spare is already reachable.
- `grow` / `admit_spares(mode="grow")` -> `Grow`.
- `admit_spares(mode="swap")` -> `Swap` into a previously dropped slot.
- `checkpoint_fallback` -> `CheckpointFallback`.

The coordinator should store the serialized syntax with the committed recovery
proposal so graphing and benchmark comparison can explain not just what happened
but which alternatives were available.
