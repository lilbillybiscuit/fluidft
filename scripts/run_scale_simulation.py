#!/usr/bin/env python3
"""HANDOFF §17.13 scale simulation runner.

For a sweep of cluster sizes (512 / 4096 / 16384 / 100K) and event distributions
(single GPU loss / node loss / rack loss / degradation / join / preempt),
build a representative LayoutState and call the recovery solver. Emit:

  scripts_runs/scale_simulation/scale_summary.csv  -- one row per (size, event)
  scripts_runs/scale_simulation/mechanism_freq.csv -- selected-mechanism frequency

Per HANDOFF §17.13, the headline outputs are planner latency, retained capacity,
smoothness gap, and frequency of each selected mechanism.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import itertools

from fluidft.api.policy import Allow, RecoveryPolicy
from fluidft.core.state import (
    Axis,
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
    simple_dp_state,
)
from fluidft.planner import recover


# Qwen2.5-7B geometry: 28 layers, hidden=3584, 7 projections per layer
# (q/k/v/o/gate/up/down). The planner-scalability sweep uses the same
# convention: regions_per_layer * n_layers entries from a flat
# (param, optimizer) sequence, so 7 * 28 = 196 regions total.
_QWEN7B_REGIONS_PER_LAYER = 7
_QWEN7B_N_LAYERS = 28
_QWEN7B_HIDDEN = 3584


def _attach_qwen7b_regions(state: LayoutState) -> LayoutState:
    """Replace the toy 4-region state with a Qwen2.5-7B-shaped one."""
    regions: dict[str, StateRegion] = {}
    for layer in range(_QWEN7B_N_LAYERS):
        for slot in ("q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"):
            fqn = f"layers.{layer}.{slot}.weight"
            regions[fqn] = StateRegion(
                fqn, RegionKind.PARAM, "exact", fqn=fqn,
                shape=(_QWEN7B_HIDDEN, _QWEN7B_HIDDEN), dtype="bfloat16",
            )
            opt_fqn = f"{fqn}.exp_avg"
            regions[opt_fqn] = StateRegion(
                opt_fqn, RegionKind.OPTIMIZER, "exact", fqn=opt_fqn,
                shape=(_QWEN7B_HIDDEN, _QWEN7B_HIDDEN), dtype="bfloat16",
            )
    n_keep = _QWEN7B_REGIONS_PER_LAYER * _QWEN7B_N_LAYERS
    regions = dict(itertools.islice(regions.items(), n_keep))
    sources = SourceTable({
        rid: [
            RecoverySource(kind="live_owner",
                            ref=StorageRef(kind="device", location="all")),
            RecoverySource(kind="peer_replica",
                            ref=StorageRef(kind="peer", location="all")),
        ]
        for rid in regions
    })
    return replace(state, regions=regions, sources=sources)


SIZES = (512, 4096, 16384, 100_000)


def _layout_for_size(size: int) -> dict[str, int]:
    # Pick a balanced DP×TP×PP split so that mesh shapes are realistic.
    if size < 64:
        return {"dp": size, "tp": 1, "pp": 1}
    if size < 1024:
        return {"dp": size // 8, "tp": 8, "pp": 1}
    if size < 8192:
        return {"dp": size // 16, "tp": 8, "pp": 2}
    return {"dp": size // 64, "tp": 8, "pp": 8}


def _build_state(size: int) -> tuple[LayoutState, RecoveryPolicy]:
    axes = _layout_for_size(size)
    policy = RecoveryPolicy(
        allow=[
            Allow.RebalanceWork,
            Allow.BypassUnit,
            Allow.DropStructuralUnit,
            Allow.SwapSpare,
            Allow.Reshard,
            Allow.RestoreCheckpoint,
        ],
        min_axes={"dp": 1},
        valid_sizes={k: set(range(1, v + 1)) for k, v in axes.items()},
    )
    state = simple_dp_state(size, policy=policy)
    mesh = MeshSpec("train").axes(
        **{k: Axis(v, min_size=1, valid_sizes=set(range(1, v + 1))) for k, v in axes.items()}
    )
    realizations = (
        RealizationSpec("dp0", "data_parallel", ("dp",)),
        RealizationSpec("tp0", "tensor_parallel", ("tp",)) if axes["tp"] > 1 else None,
        RealizationSpec("pp0", "pipeline_parallel", ("pp",)) if axes["pp"] > 1 else None,
    )
    realizations = tuple(r for r in realizations if r is not None)
    state = replace(
        state,
        organization=Organization(meshes={"train": mesh}),
        realizations=realizations,
    )
    state = _attach_qwen7b_regions(state)
    return state, policy


def _events_for_size(size: int) -> list[tuple[str, ResourceEvent]]:
    out: list[tuple[str, ResourceEvent]] = []
    out.append(("single_gpu_loss", ResourceEvent.loss("0")))
    out.append(("degrade_severe", ResourceEvent.degrade("0", 0.1)))
    if size >= 8:
        out.append(("node_loss", ResourceEvent("node_loss:0", "node_loss", tuple(str(i) for i in range(8)))))
    if size >= 64:
        out.append(("rack_loss", ResourceEvent("rack_loss:0", "node_loss", tuple(str(i) for i in range(64)))))
    out.append(("join_one", ResourceEvent("join:1", "join", str(size))))
    out.append(("preempt_one", ResourceEvent("preempt:0", "preempt", "0")))
    axes = _layout_for_size(size)
    if axes["tp"] > 1:
        out.append(("tp_axis_loss", ResourceEvent.axis_loss("tp", axes["tp"] - 1, dp_index=0)))
    return out


def _retained(decision: Any, original_size: int) -> float:
    if not decision.ok:
        return 0.0
    return len(decision.plan.target_state.active_devices) / max(1, original_size)


def _ideal(event: ResourceEvent, original_size: int) -> float:
    failed = len(event.subjects) if isinstance(event.subjects, tuple) else 1
    if event.kind in {"join", "preempt"}:
        # Not a permanent loss
        return 1.0
    return max(0.0, (original_size - failed) / max(1, original_size))


def _dp_drop_capacity(state: LayoutState, event: ResourceEvent) -> float:
    if "dp" not in state.mesh.axis_names:
        return 0.0
    dp = state.mesh.axis("dp").size
    if dp <= 1:
        return 0.0
    return (dp - 1) / dp


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="runs/scale_simulation")
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="*",
        default=list(SIZES),
        help="Cluster sizes to sweep. HANDOFF §17.13 default: 512 4096 16384 100000.",
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    mechanism_freq: dict[int, dict[str, int]] = {}

    for size in args.sizes:
        state, policy = _build_state(size)
        mechanism_freq[size] = {}
        for event_name, event in _events_for_size(size):
            backend_features = {"dtensor_tp_reshard", "shard_map_metadata"}
            t0 = time.perf_counter()
            decision = recover(state, event, policy=policy, backend_features=backend_features)
            planner_latency_ms = (time.perf_counter() - t0) * 1000.0
            selected = decision.plan.as_dict()["action"]
            mechanism_freq[size].setdefault(selected, 0)
            mechanism_freq[size][selected] += 1
            retained = _retained(decision, size)
            ideal = _ideal(event, size)
            dp_drop = _dp_drop_capacity(state, event)
            summary_rows.append(
                {
                    "size": size,
                    "event": event_name,
                    "event_kind": str(event.kind),
                    "ok": decision.ok,
                    "selected_action": selected,
                    "candidate_count": len(decision.candidates),
                    "rejected_count": len(decision.rejected),
                    "fluid_retained_capacity": retained,
                    "dp_drop_retained_capacity": dp_drop,
                    "ideal_retained_capacity": ideal,
                    "smoothness_gap": max(0.0, ideal - retained),
                    "dp_drop_gap": max(0.0, ideal - dp_drop),
                    "planner_latency_ms": planner_latency_ms,
                }
            )

    summary_path = out_dir / "scale_summary.csv"
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    mechanism_path = out_dir / "mechanism_freq.csv"
    with mechanism_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["size", "mechanism", "count"])
        for size, freq in mechanism_freq.items():
            for mech, count in sorted(freq.items()):
                writer.writerow([size, mech, count])

    overview_path = out_dir / "overview.json"
    overview_path.write_text(
        json.dumps(
            {
                "sizes_tested": args.sizes,
                "scenarios_per_size": {size: len(_events_for_size(size)) for size in args.sizes},
                "mechanism_frequencies": mechanism_freq,
                "max_planner_latency_ms": max(row["planner_latency_ms"] for row in summary_rows),
                "min_planner_latency_ms": min(row["planner_latency_ms"] for row in summary_rows),
                "mean_smoothness_gap": (
                    sum(row["smoothness_gap"] for row in summary_rows) / len(summary_rows)
                ),
                "rows": len(summary_rows),
            },
            indent=2,
            sort_keys=True,
        )
    )

    print(f"Wrote {summary_path}")
    print(f"Wrote {mechanism_path}")
    print(f"Wrote {overview_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
