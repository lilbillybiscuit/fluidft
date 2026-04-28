"""Planner scenarios on a DP x TP x PP mesh.

Demonstrates how the Transition Calculus' planner picks different
transitions depending on *which axis* is affected and *which event* is
observed. The same state, the same policy, different events --- different
plans.

This example runs entirely in the framework-neutral compute + observe
layers. No training happens; we're just exercising the planner's
enumeration and tie-breaking logic.

    python examples/multiaxis_scenarios.py
"""

from __future__ import annotations

import fluidft as flft
from fluidft.compute.axes import Replicated, Sharded, Staged
from fluidft.compute.objects import Axis, TypedDeviceMesh
from fluidft.observe.events import Degrade, Loss


def build_dp_tp_pp_state(dp=2, tp=4, pp=2) -> flft.TrainingState:
    """Construct a 3D mesh: DP=dp x TP=tp x PP=pp."""
    world = dp * tp * pp
    devices = [
        flft.Device(id=i, type="cuda", mem=15 * 1024**3, flops=8.1e12, node_id=i // 8)
        for i in range(world)
    ]
    mesh = TypedDeviceMesh(
        devices=list(devices),
        axes=[
            Axis(name="dp", size=dp, type=Replicated()),
            Axis(name="pp", size=pp, type=Staged()),
            Axis(name="tp", size=tp, type=Sharded()),
        ],
    )
    tensors = [
        flft.TensorMeta(fqn=f"layer{i}.qkv", shape=(1024, 3072), dtype="float32",
                        role="parameter")
        for i in range(4)
    ]
    layout = flft.Layout(mesh=mesh, pi={})
    opt_state = {t.fqn: flft.OptimizerStateMeta(fqn=t.fqn) for t in tensors}
    return flft.TrainingState(
        devices=devices, mesh=mesh, tensors=tensors, layout=layout,
        optimizer_state=opt_state,
    )


def run_scenario(name: str, state: flft.TrainingState, event, policy=None):
    if policy is None:
        policy = flft.Policy.default()
    planner = flft.Planner(policy=policy)
    plan = planner.plan(state, event)
    axes = f"DP={state.mesh.axes[0].size} x PP={state.mesh.axes[1].size} x TP={state.mesh.axes[2].size}"
    chosen = type(plan).__name__ if plan is not None else "(none)"
    print(f"  {name:<45}  [{axes}] --> {chosen}")
    return plan


def main():
    state = build_dp_tp_pp_state(dp=2, tp=4, pp=2)  # 16 GPUs
    print("=" * 80)
    print(f"State: {len(state.devices)} devices, mesh = "
          f"DP={state.mesh.axes[0].size} x PP={state.mesh.axes[1].size} x TP={state.mesh.axes[2].size}")
    print(f"Policy: {flft.Policy.default()}")
    print("=" * 80)

    print("\nSCENARIO A --- single device lost, by position:")
    for rank in [0, 5, 10, 15]:
        device = state.devices[rank]
        event = Loss(device=device)
        run_scenario(f"Loss(rank={rank})", state, event)

    print("\nSCENARIO B --- degraded device (straggler):")
    for alpha in [0.8, 0.5, 0.2]:
        device = state.devices[3]
        event = Degrade(device=device, alpha=alpha)
        run_scenario(f"Degrade(rank=3, alpha={alpha})", state, event)

    print("\nSCENARIO C --- device loss at each DP replica:")
    # Rank 0 is in DP replica 0; Rank 8 is in DP replica 1.
    for replica_name, rank in [("DP replica 0", 0), ("DP replica 1", 8)]:
        device = state.devices[rank]
        event = Loss(device=device)
        run_scenario(f"Loss on {replica_name} (rank={rank})", state, event)

    print("\nSCENARIO D --- shrunk to DP=1 (no Replicated redundancy):")
    dp1_state = build_dp_tp_pp_state(dp=1, tp=4, pp=2)  # 8 GPUs, no DP
    for rank in [0, 3, 7]:
        device = dp1_state.devices[rank]
        event = Loss(device=device)
        # With DP=1 there's no peer replica, so most in-memory paths are
        # infeasible --- the planner should fall back to CheckpointFallback.
        run_scenario(f"Loss(rank={rank})", dp1_state, event)

    print("\n" + "=" * 80)
    print("Interpretation:")
    print("  DP replica losses --> DropUnit (zero data movement, ~200ms).")
    print("  Mild stragglers   --> Rebalance (weight adjustment, <1ms).")
    print("  Severe stragglers --> Bypass (skip one step) or Swap.")
    print("  No DP, but TP>1   --> Shrink on the TP axis (uses peer shards).")
    print("  No redundancy at  --> CheckpointFallback (50-200s), last resort when")
    print("  all; shapes too     no in-memory layout on survivors is valid.")
    print("  specific for Shrink")
    print("")
    print("All the above picked without running a single collective or loading torch.")


if __name__ == "__main__":
    main()
