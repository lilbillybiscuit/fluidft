#!/usr/bin/env python
"""Pipeline-parallel recovery simulation.

This example is intentionally framework-light: it validates the FluidFT
declarative PP recovery contract without depending on a specific pipeline
runtime.  A real torch pipeline adapter should lower the emitted operations
into PipelineStage rebuilds and layer/optimizer movement.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import fluidft as flft
from fluidft.backend.sim import PipelineRecoverySimulator


def _make_state(*, dp: int, tp: int, pp: int, layers: int):
    devices = [
        flft.Device(
            id=i,
            type="cuda",
            mem=80 * 1024**3,
            flops=312e12,
            node_id=i // max(tp, 1),
        )
        for i in range(dp * tp * pp)
    ]
    mesh = flft.TypedDeviceMesh(
        devices=devices,
        axes=[
            flft.Axis("dp", dp, flft.Replicated()),
            flft.Axis("tp", tp, flft.Sharded()),
            flft.Axis("pp", pp, flft.Staged(num_layers=layers)),
        ],
    )
    tensors = [
        flft.TensorMeta("qwen.layers.weight", (4096, 4096), "bf16", "parameter"),
    ]
    layout = flft.Layout(mesh=mesh)
    layout.set_placement("qwen.layers.weight", "tp", flft.Shard(0))
    layout.set_layer_assignment("pp", flft.Staged.contiguous_assignment(layers, pp))
    state = flft.TrainingState(
        devices=devices,
        mesh=mesh,
        tensors=tensors,
        layout=layout,
        optimizer_state={
            "qwen.layers.weight": flft.OptimizerStateMeta(
                fqn="qwen.layers.weight",
                m_placement={"dp": flft.Replicate(), "tp": flft.Shard(0), "pp": flft.Replicate()},
                v_placement={"dp": flft.Replicate(), "tp": flft.Shard(0), "pp": flft.Replicate()},
            )
        },
        micro_batch_size=1,
        layer_mem_bytes=256 * 1024**2,
    )
    return state


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dp", type=int, default=1)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--pp", type=int, default=4)
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--failed-device", type=int, default=2)
    parser.add_argument("--microbatches", type=int, default=4)
    parser.add_argument("--jsonl", type=Path, default=None)
    args = parser.parse_args()

    state = _make_state(dp=args.dp, tp=args.tp, pp=args.pp, layers=args.layers)
    parallel = (
        flft.parallelism("dp", "tp", "pp")
        .bind(flft.data_parallel("dp"))
        .bind(flft.tensor_parallel("tp", implementation="dtensor"))
        .bind(flft.pipeline_parallel("pp", schedule="1f1b", state_source="dp_peer"))
    )
    errors = parallel.validate_against_mesh(state.mesh)
    if errors:
        raise SystemExit("; ".join(errors))

    sim = PipelineRecoverySimulator(
        state=state,
        planner=flft.Planner(flft.Policy.default()),
    )
    started = time.time()
    sim.begin_step(microbatches=args.microbatches)
    recovery = sim.fail_device(args.failed_device)
    elapsed = time.time() - started

    record = {
        "event": "pp_recovery_sim",
        "elapsed_s": elapsed,
        "transition": recovery.transition,
        "lost_steps": recovery.lost_steps,
        "pre_epoch": recovery.pre_epoch,
        "post_epoch": recovery.post_epoch,
        "ops": list(recovery.ops),
        "mesh_shape": list(recovery.state.mesh.shape),
        "layer_assignment": recovery.state.layout.layer_assignment("pp"),
        "parallelism": parallel.as_record(),
        "log": sim.log,
        "valid": flft.validate(recovery.state).ok,
    }
    line = json.dumps(record, sort_keys=True)
    if args.jsonl is not None:
        args.jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.jsonl.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
