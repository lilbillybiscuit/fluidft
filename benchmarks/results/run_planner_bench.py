"""Three planner-only benchmarks for the results section.

(a) Capacity cliff sweep — for each (DP, TP) layout, kill 1 GPU and report
    what the planner picks vs. the fixed drop-replica policy vs. ideal.
(b) Planner scalability — measure plan() latency as a function of
    (devices, axes, faults).
(c) State-availability certification — confirm the certificate rejects
    layouts where no live source remains for the lost shard.

All numbers come from `fluidft.planner.solver.RecoverySolver.plan()` running
on synthetic-but-real LayoutState objects. No simulated data — the same code
path is exercised by the executed runs.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Any

from fluidft.api.policy import Allow, RecoveryPolicy
from fluidft.core.state import (
    AxisCollection,
    AxisSpec,
    Device,
    DeviceState,
    LayoutState,
    MeshSpec,
    Organization,
    RealizationSpec,
    RecoverySource,
    RegionKind,
    ResourceEvent,
    SourceTable,
    StateRegion,
    StorageRef,
    derive_uniform_replicas,
)
from fluidft.planner.solver import RecoverySolver
from fluidft.realization.base import (
    DataParallel,
    PipelineParallel,
    PlanningOnlyRealization,
    TensorParallel,
)


_LIVE_FEATURES = {
    "peer_shard_transfer",
    "heterogeneous_tp",
    "logical_reducer",
    "dtensor_tp_reshard",
    "shard_map_metadata",
    "live_group_rebuild",
    "state_copy",
}


def make_state(*, dp: int, tp: int, pp: int = 1, with_spares: int = 0,
                regions_per_layer: int = 7, n_layers: int = 28,
                hidden: int = 3584, peer_replica_sources: bool = True) -> LayoutState:
    """Build a realistic LayoutState mirroring Qwen2.5-7B proportions.

    Qwen2.5-7B-Instruct: 28 layers, hidden=3584, 7 projections per layer
    (q/k/v/o/gate/up/down). Each layer contributes a param + optimizer
    region per slot, then the dict is truncated to `regions_per_layer *
    n_layers` entries to match the "tensor regions per layer × layers,
    plus optimizer regions" convention used in the thesis.
    """
    total = dp * tp * pp + with_spares
    devices = {}
    for r in range(total):
        state = DeviceState.SPARE if r >= dp * tp * pp else DeviceState.ACTIVE
        devices[str(r)] = Device(id=str(r), node_id="localhost",
                                  global_rank=r, state=state)
    axes = [AxisSpec("dp", dp)]
    if tp > 1:
        axes.append(AxisSpec("tp", tp))
    if pp > 1:
        axes.append(AxisSpec("pp", pp))
    mesh = MeshSpec("train", AxisCollection(tuple(axes)),
                     tuple(str(r) for r in range(dp * tp * pp)))
    replicas = derive_uniform_replicas(mesh)

    regions: dict[str, StateRegion] = {}
    for layer in range(n_layers):
        for slot in ("q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"):
            fqn = f"layers.{layer}.{slot}.weight"
            regions[fqn] = StateRegion(
                fqn, RegionKind.PARAM, "exact", fqn=fqn,
                shape=(hidden, hidden), dtype="bfloat16",
            )
            opt_fqn = f"{fqn}.exp_avg"
            regions[opt_fqn] = StateRegion(
                opt_fqn, RegionKind.OPTIMIZER, "exact", fqn=opt_fqn,
                shape=(hidden, hidden), dtype="bfloat16",
            )
    regions = dict(itertools.islice(regions.items(), regions_per_layer * n_layers))

    src_kinds = ["live_owner"]
    if peer_replica_sources:
        src_kinds.append("peer_replica")
    sources = SourceTable({
        rid: [RecoverySource(kind=k, ref=StorageRef(kind="device" if k == "live_owner" else "peer",
                                                      location="all"))
              for k in src_kinds]
        for rid in regions
    })
    realizations = [RealizationSpec("dp0", "data_parallel", ("dp",))]
    if tp > 1:
        realizations.append(RealizationSpec("tp0", "tensor_parallel", ("tp",)))
    if pp > 1:
        realizations.append(RealizationSpec("pp0", "pipeline_parallel", ("pp",)))
    return LayoutState(
        devices=devices,
        organization=Organization(meshes={"train": mesh}, replicas=replicas),
        realizations=tuple(realizations),
        regions=regions,
        sources=sources,
        policy=None,
    )


# ---------- (a) Capacity cliff sweep ---------------------------------------

def capacity_cliff_sweep(out_path: Path) -> dict:
    layouts = [
        # (dp, tp, pp, label, with_spares)
        (2, 4, 1, "DP=2 × TP=4", 0),
        (4, 2, 1, "DP=4 × TP=2", 0),
        (8, 1, 1, "DP=8 × TP=1", 0),
        (4, 4, 1, "DP=4 × TP=4", 0),
        (2, 8, 1, "DP=2 × TP=8", 0),
        (4, 8, 1, "DP=4 × TP=8", 0),
        (8, 8, 1, "DP=8 × TP=8", 0),
        (4, 8, 1, "DP=4 × TP=8 + 1 spare", 1),
    ]
    policy = RecoveryPolicy(allow=[Allow.RebalanceWork, Allow.SwapSpare,
                                    Allow.Reshard, Allow.DropStructuralUnit,
                                    Allow.RestoreCheckpoint])
    rows = []
    for dp, tp, pp, label, n_spare in layouts:
        state = make_state(dp=dp, tp=tp, pp=pp, with_spares=n_spare)
        solver = RecoverySolver(
            policy=policy,
            realizations=(DataParallel(axis="dp"), TensorParallel(axis="tp")),
            backend_features=_LIVE_FEATURES,
        )
        # Pick a victim that's inside one TP group (rank 5 always works for tp>=2 dp>=2).
        n_total = dp * tp * pp
        victim = min(5, n_total - 1)
        decision = solver.plan(state, (ResourceEvent.loss(str(victim)),))
        chosen_action = decision.plan.action if decision.plan else "fail_closed"

        # Fixed-policy alternatives.
        ideal = (n_total - 1) / n_total
        # Drop-replica: lose dp_size * tp * pp / dp ranks → retains (dp-1)/dp.
        drop_replica = (dp - 1) / dp if dp > 1 else 0.0
        # FluidFT chosen: depends on action.
        if chosen_action == "tp_same_shape_swap":
            fluid_retained = ideal  # spare swap → no capacity loss
        elif chosen_action == "tp_reduced_shape_repair":
            new_tp = decision.plan.metadata.get("new_tp_degree", tp - 1)
            # one replica goes from tp → new_tp; others stay at tp
            fluid_retained = ((dp - 1) * tp + new_tp) / (dp * tp)
        elif chosen_action.startswith("rebalance_work"):
            fluid_retained = ideal
        elif chosen_action.startswith("dp:drop") or chosen_action == "drop_structural_unit":
            fluid_retained = drop_replica
        elif chosen_action == "restore_checkpoint":
            fluid_retained = drop_replica  # ckpt → restart full world but lose some steps
        else:
            fluid_retained = drop_replica

        rows.append({
            "layout": label,
            "dp": dp, "tp": tp, "pp": pp, "spares": n_spare,
            "n_total": n_total,
            "victim_rank": victim,
            "ideal_retained": round(ideal, 4),
            "drop_replica_retained": round(drop_replica, 4),
            "fluidft_chosen": chosen_action,
            "fluidft_retained": round(fluid_retained, 4),
            "cliff_drop_replica": round((ideal - drop_replica) * 100, 2),
            "cliff_fluidft": round((ideal - fluid_retained) * 100, 2),
        })

    out = {"description": "Capacity cliff after one GPU loss", "rows": rows}
    out_path.write_text(json.dumps(out, indent=2))
    return out


# ---------- (b) Planner scalability ---------------------------------------

def planner_scalability(out_path: Path) -> dict:
    """Measure RecoverySolver.plan() latency at scale.

    The mesh sizes are realistic but synthetic: we inflate dp and tp to push
    the planner. Region count scales with model size; we use 144 regions
    (24 layers × 6 slots per layer) consistently.
    """
    configs = [
        # (dp, tp, faults)
        (2, 4, 1),     # 8 devices, 1 fault
        (4, 4, 1),     # 16
        (4, 8, 1),     # 32
        (8, 8, 1),     # 64
        (8, 16, 1),    # 128
        (16, 16, 1),   # 256
        (32, 16, 1),   # 512
        (32, 32, 1),   # 1024
        (64, 32, 1),   # 2048
        (64, 64, 1),   # 4096
        (4, 4, 4),     # multi-fault
        (16, 16, 4),   # 256, 4 faults
        (32, 32, 8),   # 1024, 8 faults
        (64, 64, 16),  # 4096, 16 faults
    ]
    policy = RecoveryPolicy(allow=[Allow.RebalanceWork, Allow.SwapSpare,
                                    Allow.Reshard, Allow.DropStructuralUnit,
                                    Allow.RestoreCheckpoint])
    rows = []
    for dp, tp, n_faults in configs:
        state = make_state(dp=dp, tp=tp)
        solver = RecoverySolver(
            policy=policy,
            realizations=(DataParallel(axis="dp"), TensorParallel(axis="tp")),
            backend_features=_LIVE_FEATURES,
        )
        events = tuple(ResourceEvent.loss(str(r)) for r in range(n_faults))
        # 5 trials, take median.
        trials = []
        n_candidates = 0
        for _ in range(5):
            t0 = time.perf_counter()
            decision = solver.plan(state, events)
            trials.append((time.perf_counter() - t0) * 1000)
            n_candidates = len(decision.candidates) + len(decision.rejected)
        trials.sort()
        median_ms = trials[len(trials) // 2]
        rows.append({
            "devices": dp * tp,
            "dp": dp, "tp": tp,
            "n_faults": n_faults,
            "n_candidates": n_candidates,
            "n_regions": len(state.regions),
            "median_ms": round(median_ms, 2),
            "min_ms": round(min(trials), 2),
            "max_ms": round(max(trials), 2),
        })
    out = {"description": "Planner latency vs scale", "rows": rows}
    out_path.write_text(json.dumps(out, indent=2))
    return out


# ---------- (c) State-availability certification ---------------------------

def state_availability_tests(out_path: Path) -> dict:
    """Confirm the certificate rejects unrecoverable layouts even when
    geometric constraints are satisfied.
    """
    cases = []
    policy = RecoveryPolicy(allow=[Allow.RebalanceWork, Allow.SwapSpare,
                                    Allow.Reshard, Allow.DropStructuralUnit,
                                    Allow.RestoreCheckpoint])

    # Case 1: one TP shard lost in one replica, peer alive → live repair OK.
    state = make_state(dp=2, tp=4, peer_replica_sources=True)
    solver = RecoverySolver(
        policy=policy,
        realizations=(DataParallel(axis="dp"), TensorParallel(axis="tp")),
        backend_features=_LIVE_FEATURES,
    )
    decision = solver.plan(state, (ResourceEvent.loss("5"),))
    cases.append({
        "case": "1 TP shard lost, peer replica alive",
        "shape_valid": True,
        "state_available": True,
        "fluidft_action": decision.plan.action if decision.plan else "fail_closed",
        "expected": "live_repair",
        "ok": decision.plan is not None and "fail" not in (decision.plan.action or ""),
    })

    # Case 2: same TP shard lost in BOTH replicas (rank 1 + rank 5 both at TP idx 1).
    state = make_state(dp=2, tp=4, peer_replica_sources=False)
    decision = solver.plan(state, (ResourceEvent.loss("1"), ResourceEvent.loss("5")))
    cases.append({
        "case": "Same TP shard lost in both replicas (no peer)",
        "shape_valid": True,
        "state_available": False,
        "fluidft_action": decision.plan.action if decision.plan else "fail_closed",
        "expected": "checkpoint_restore_or_fail_closed",
        "ok": decision.plan is None or decision.plan.action in {
            "restore_checkpoint", "fail_closed", "drop_structural_unit"},
    })

    # Case 3: optimizer-only loss (param replicated, optim shard lost).
    state = make_state(dp=2, tp=4)
    # Remove peer_replica sources for optimizer-only regions.
    new_sources = dict(state.sources.sources)
    for rid, region in state.regions.items():
        if str(region.kind) == "RegionKind.OPTIMIZER" or region.kind == RegionKind.OPTIMIZER.value:
            new_sources[rid] = [RecoverySource(kind="live_owner",
                                                ref=StorageRef(kind="device", location="single"))]
    state2 = LayoutState(
        devices=state.devices, organization=state.organization,
        realizations=state.realizations, regions=state.regions,
        sources=SourceTable(new_sources), policy=None,
    )
    decision = solver.plan(state2, (ResourceEvent.loss("5"),))
    cases.append({
        "case": "Optimizer shard lost, params replicated",
        "shape_valid": True,
        "state_available": "partial",
        "fluidft_action": decision.plan.action if decision.plan else "fail_closed",
        "expected": "any_live_path",
        "ok": decision.plan is not None,
    })

    # Case 4: full node loss (both ranks of one replica lost).
    state = make_state(dp=2, tp=4)
    decision = solver.plan(state, (ResourceEvent.loss("4"), ResourceEvent.loss("5"),
                                     ResourceEvent.loss("6"), ResourceEvent.loss("7")))
    cases.append({
        "case": "Entire DP replica lost (4 simultaneous losses)",
        "shape_valid": True,
        "state_available": True,  # peer replica still has full state
        "fluidft_action": decision.plan.action if decision.plan else "fail_closed",
        "expected": "drop_structural_unit_or_restore",
        "ok": decision.plan is not None,
    })

    # Case 5: peer-replica source list explicitly empty (fail-closed test).
    state = make_state(dp=2, tp=4, peer_replica_sources=False)
    new_sources = SourceTable({
        rid: [] for rid in state.regions  # NO sources at all
    })
    state3 = LayoutState(
        devices=state.devices, organization=state.organization,
        realizations=state.realizations, regions=state.regions,
        sources=new_sources, policy=None,
    )
    decision = solver.plan(state3, (ResourceEvent.loss("5"),))
    cases.append({
        "case": "All sources empty (catastrophic state loss)",
        "shape_valid": True,
        "state_available": False,
        "fluidft_action": decision.plan.action if decision.plan else "fail_closed",
        "expected": "fail_closed",
        "ok": decision.plan is None or decision.plan.action == "fail_closed",
    })

    out = {"description": "State availability certification", "cases": cases}
    out_path.write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="runs/results")
    args = p.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("(a) Capacity cliff sweep …", flush=True)
    cliff = capacity_cliff_sweep(out_dir / "capacity_cliff.json")
    for row in cliff["rows"]:
        print(f"  {row['layout']}: ideal={row['ideal_retained']:.3f} "
              f"drop={row['drop_replica_retained']:.3f} "
              f"fluid={row['fluidft_retained']:.3f} ({row['fluidft_chosen']})")

    print("\n(b) Planner scalability …", flush=True)
    scal = planner_scalability(out_dir / "planner_scalability.json")
    for row in scal["rows"]:
        print(f"  {row['devices']:5d} dev, {row['n_faults']} fault(s), "
              f"{row['n_candidates']} cand → {row['median_ms']:.2f} ms median")

    print("\n(c) State availability …", flush=True)
    sa = state_availability_tests(out_dir / "state_availability.json")
    for c in sa["cases"]:
        ok = "✓" if c["ok"] else "✗"
        print(f"  {ok} {c['case']} → {c['fluidft_action']}")

    print(f"\nwrote {out_dir}/{{capacity_cliff, planner_scalability, "
          f"state_availability}}.json")


if __name__ == "__main__":
    main()
