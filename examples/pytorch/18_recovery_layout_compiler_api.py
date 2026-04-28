"""Small Fluid-RLC API example.

This is intentionally framework-light: it shows the declarative recovery
surface a PyTorch training script would use, while the concrete model forward
and optimizer step remain normal PyTorch code.
"""

from __future__ import annotations

import json

import fluidft as fluid


def build_runtime() -> fluid.RuntimeState:
    devices = [
        fluid.Device(id=i, type="cuda", mem=16 * (1024**3), flops=8e12, node_id=i // 4)
        for i in range(8)
    ]
    mesh = fluid.TypedDeviceMesh(
        devices=devices,
        axes=[
            fluid.Axis("dp", 2, fluid.Replicated()),
            fluid.Axis("pp", 4, fluid.Staged(num_layers=8)),
        ],
    )
    tensor = fluid.TensorMeta("model.embed.weight", (4096, 4096), "bf16")
    layout = fluid.Layout(mesh=mesh)
    layout.set_layer_assignment("pp", fluid.Staged.contiguous_assignment(8, 4))
    training = fluid.TrainingState(
        devices=devices,
        mesh=mesh,
        tensors=[tensor],
        layout=layout,
        optimizer_state={
            tensor.fqn: fluid.OptimizerStateMeta(
                fqn=tensor.fqn,
                m_placement={"dp": fluid.Replicate(), "pp": fluid.Replicate()},
                v_placement={"dp": fluid.Replicate(), "pp": fluid.Replicate()},
            )
        },
    )
    spec = (
        fluid.parallelism("dp", "pp")
        .bind(fluid.data_parallel("dp"))
        .bind(fluid.pipeline_parallel("pp", state_source="dp_peer"))
    )
    return fluid.RuntimeState(
        training=training,
        parallelism=spec,
        regions=[
            fluid.region("params", "params", sources=[fluid.source("dp_peer")]),
            fluid.region("optimizer", "optimizer", sources=[fluid.source("dp_peer")]),
            fluid.region("activations", "activation", critical=False, sources=[fluid.source("recompute_boundary")]),
        ],
    )


def main() -> None:
    policy = fluid.recovery(
        preserve=[
            fluid.Exact("params"),
            fluid.Exact("optimizer"),
            fluid.Replayable("rng"),
            fluid.Recompute("activations"),
        ],
        allow=["drop_replica", "repartition_stage", "restore_checkpoint"],
        objective=fluid.Minimize(rollback=100, lost_capacity=20, recovery_time=1),
        min_replicas=1,
    )
    runtime = build_runtime()

    # External sidecar/control-plane failure: rank/device 5 is dp=1, pp=1.
    decision = fluid.recover(runtime, fluid.FaultEvent.loss(5), policy=policy)
    print(json.dumps(decision.as_record(), indent=2))


if __name__ == "__main__":
    main()
