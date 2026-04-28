"""A tour of the Transition Calculus through the four-layer API.

This example walks through each layer of the specification without running
any real training. It's the shortest complete demonstration of what the
paradigm *is*: a typed training state (L1), observable events (L2),
algebraic transitions (L3), and a pluggable execution backend (L4).

Runs with zero framework dependencies (no torch, no jax). Uses the
simulation backend for Layer 4.

    python examples/paradigm_tour.py
"""

from __future__ import annotations

import fluidft as flft
from fluidft.compute.axes import Replicated, Sharded
from fluidft.compute.objects import Axis, TypedDeviceMesh
from fluidft.observe.events import Degrade, Loss
from fluidft.backend.sim import SimulationBackend


# ---------------------------------------------------------------------------
# Layer 1 --- Placement Algebra
# ---------------------------------------------------------------------------

def build_state() -> flft.TrainingState:
    """Construct a DP=4 x TP=2 typed distributed state.

    All of this is pure data: no process groups, no CUDA, no torch. The
    mesh is a TypedDeviceMesh; the axes carry Replicated/Sharded types
    that declare how the axis behaves under transitions.
    """
    devices = [
        flft.Device(id=i, type="cuda", mem=15 * 1024**3, flops=8.1e12, node_id=0)
        for i in range(8)
    ]
    mesh = TypedDeviceMesh(
        devices=list(devices),
        axes=[
            Axis(name="dp", size=4, type=Replicated()),
            Axis(name="tp", size=2, type=Sharded()),
        ],
    )
    tensors = [
        flft.TensorMeta(fqn="block0.qkv", shape=(512, 1536), dtype="float32",
                        role="parameter"),
        flft.TensorMeta(fqn="block0.proj", shape=(512, 512), dtype="float32",
                        role="parameter"),
    ]
    layout = flft.Layout(mesh=mesh, pi={})
    opt_state = {t.fqn: flft.OptimizerStateMeta(fqn=t.fqn) for t in tensors}
    return flft.TrainingState(
        devices=devices, mesh=mesh, tensors=tensors, layout=layout,
        optimizer_state=opt_state,
    )


def demo_l1():
    print("=" * 70)
    print("Layer 1 --- Placement Algebra")
    print("=" * 70)

    state = build_state()
    print(f"mesh: {state.mesh.axes[0].name}={state.mesh.axes[0].size} ({state.mesh.axes[0].type}), "
          f"{state.mesh.axes[1].name}={state.mesh.axes[1].size} ({state.mesh.axes[1].type})")
    print(f"devices: {len(state.devices)} total")
    print(f"tensors: {len(state.tensors)} parameters")

    # Validity is the conjunction of five Boolean predicates, each a
    # pure function of the state. No framework needed.
    result = flft.validate(state)
    print(f"validity: {'OK' if result.ok else 'FAILED'}")
    if not result.ok:
        for failure in result.failures:
            print(f"  - {failure}")
    print()
    return state


# ---------------------------------------------------------------------------
# Layer 2 --- Observation
# ---------------------------------------------------------------------------

def demo_l2(state: flft.TrainingState):
    print("=" * 70)
    print("Layer 2 --- Observation")
    print("=" * 70)

    # Events are functors on the cluster state. The Loss event here is a
    # special case that mutates only device state --- device 3 becomes
    # failed. The Observation layer is also where detectors live (a
    # detector emits events in response to heartbeat timeouts, NCCL
    # errors, or scheduler signals); the event itself is framework-neutral.
    loss_event = Loss(device=state.devices[3])
    degrade_event = Degrade(device=state.devices[5], alpha=0.3)

    print(f"event #1: {loss_event}")
    print(f"          affects position: {_device_position(state, state.devices[3])}")
    print(f"event #2: {degrade_event}")
    print(f"          affects position: {_device_position(state, state.devices[5])}")
    print()
    return loss_event, degrade_event


def _device_position(state: flft.TrainingState, device: flft.Device) -> dict:
    idx = state.devices.index(device)
    axes = state.mesh.axes
    tp_size = axes[1].size
    return {
        "dp": idx // tp_size,
        "tp": idx % tp_size,
    }


# ---------------------------------------------------------------------------
# Layer 3 --- Transition Grammar
# ---------------------------------------------------------------------------

def demo_l3(state: flft.TrainingState, events: list):
    print("=" * 70)
    print("Layer 3 --- Transition Grammar")
    print("=" * 70)

    planner = flft.Planner(policy=flft.Policy.default())

    for event in events:
        print(f"\nevent: {type(event).__name__}({getattr(event, 'device', None)})")
        plan = planner.plan(state, event)
        if plan is None:
            print("  planner: no feasible transition (would fall through to CheckpointFallback)")
            continue
        print(f"  chosen:  {type(plan).__name__}")
        print(f"    feasible, axis-compatible, cost-minimal among admissible candidates")
    print()


# ---------------------------------------------------------------------------
# Layer 4 --- Execution Backend
# ---------------------------------------------------------------------------

def demo_l4(state: flft.TrainingState, event):
    print("=" * 70)
    print("Layer 4 --- Execution Backend (simulation)")
    print("=" * 70)

    backend = SimulationBackend()
    planner = flft.Planner(policy=flft.Policy.default())
    plan = planner.plan(state, event)
    if plan is None:
        print("no plan; nothing to execute")
        return

    # For a DropUnit, the plan is quiesce -> rebuild_groups. The backend
    # records every operation for inspection; no real collectives run.
    print(f"executing plan ({type(plan).__name__}):")
    backend.quiesce(group="dp")
    backend.rebuild_groups({"axis": "dp", "new_size": state.mesh.axes[0].size - 1})
    for name, details in backend.op_log:
        print(f"  -> {name}({details})")

    # Apply the transition to the training state to get the new state.
    result = plan.apply(state)
    new_state = result.new_state
    print(f"\npost-transition mesh: "
          f"{new_state.mesh.axes[0].name}={new_state.mesh.axes[0].size}, "
          f"{new_state.mesh.axes[1].name}={new_state.mesh.axes[1].size}")
    print(f"post-transition validity: {flft.validate(new_state).ok}")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("\n*** The Transition Calculus --- a four-layer tour ***\n")
    state = demo_l1()
    events = demo_l2(state)
    demo_l3(state, events)
    # Execute the first event (a Loss on device 3 --- should pick DropUnit).
    demo_l4(state, events[0])

    print("=" * 70)
    print("Summary")
    print("=" * 70)
    print("Every step above ran with zero framework dependencies:")
    print("  * fluidft.compute --- no torch, no jax")
    print("  * fluidft.observe --- no torch, no jax")
    print("  * fluidft.backend.sim --- pure Python")
    print("Swap SimulationBackend for a PyTorch or JAX backend to execute on")
    print("real devices without changing any Layer 1-3 code.")


if __name__ == "__main__":
    main()
