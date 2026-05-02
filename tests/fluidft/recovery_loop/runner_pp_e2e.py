"""End-to-end PP recovery driven through the FluidFT planner+executor.

Distinct from ``runner.py``'s PP cycle (which hand-rolls send/recv): this
runner builds a real ``LayoutState`` for a PP-only mesh, registers a
``PipelineRuntime`` in the session, then calls ``fluid.recover(state, loss_event)``
and ``RecoveryPlanExecutor.execute(plan)``. The executor's
``_migrate_pp_layers`` handler invokes ``runtime.migrate_to(...)`` over real
NCCL send/recv. This is the load-bearing test that PP transitions are
genuinely live, not planner-only.

Verification:
  - the executor record reports a ``MIGRATE_PP_LAYERS`` op with status ``"applied"``
    and a non-zero ``moves`` count
  - the surviving ranks' parameter sums match what the donor rank held pre-migration
    (bit-exact migration over NCCL)
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

import fluidft as fluid
from fluidft.backend.pytorch.pipeline import PipelineRuntime
from fluidft.realization.base import PipelineParallelRealization


H = 64
HIDDEN = 128
NUM_LAYERS = 8


def make_layer(layer_idx: int) -> nn.Module:
    """Deterministic layer factory: the layer's weights come from a seed
    keyed on the global layer index, so a layer rebuilt on a new rank
    starts with a known parameter shape (values are overwritten by
    ``dist.recv`` during migration)."""
    g = torch.Generator(device="cpu").manual_seed(1000 + layer_idx)
    layer = nn.Linear(H, H, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.randn(H, H, generator=g))
    return layer


def emit(results_path: str, rank: int, **fields):
    rec = {"rank": rank, "ts": time.time(), **fields}
    with open(results_path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _layer_param_sum(runtime: PipelineRuntime) -> dict[int, float]:
    """For each locally-owned layer, return the sum of its weight tensor —
    a cheap fingerprint that catches any param corruption during migration."""
    out = {}
    for layer_idx, module in runtime.local_layers.items():
        s = 0.0
        for p in module.parameters():
            s += float(p.detach().sum().item())
        out[layer_idx] = s
    return out


def worker(rank, world_size, results_path, master_port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(backend="nccl", world_size=world_size, rank=rank)

    try:
        emit(results_path, rank, phase="started", world=world_size)

        # Build a PP-only LayoutState across all ranks.
        policy = fluid.RecoveryPolicy()
        state = fluid.simple_dp_state(world_size, policy=policy)
        from dataclasses import replace
        mesh = fluid.MeshSpec(
            name="train",
            axes=(fluid.AxisSpec("pp", world_size, min_size=1),),
            device_ids=tuple(state.devices),
        )
        state = replace(
            state,
            organization=fluid.Organization(meshes={"train": mesh}),
            realizations=(
                fluid.RealizationSpec("pp0", "pipeline_parallel", ("pp",),
                                      params={"num_layers": NUM_LAYERS}),
            ),
        )

        # Real PipelineRuntime: each rank materializes its share of layers.
        runtime = PipelineRuntime(
            layer_factory=make_layer,
            num_layers=NUM_LAYERS,
            pipeline_ranks=tuple(range(world_size)),
            device=device,
        )
        # Cycle the layer weights once so each rank has unique values to
        # validate that migration moves the right bytes.
        for layer_idx, module in runtime.local_layers.items():
            with torch.no_grad():
                for p in module.parameters():
                    p.add_(0.001 * (rank + 1))
        emit(results_path, rank, phase="initialized",
             local_layers=sorted(runtime.local_layers.keys()),
             assignment=list(runtime.current_assignment))

        # Snapshot pre-migration param fingerprints (per rank, per layer).
        # We'll match these against the post-migration owner's fingerprints
        # to prove the values arrived over the wire intact.
        pre_sums = _layer_param_sum(runtime)
        emit(results_path, rank, phase="pre_sums", sums=pre_sums)

        # Build the session and executor that drive recovery.
        from fluidft.runtime.executor import RecoveryPlanExecutor

        class Session:
            pass

        session = Session()
        session.state = state
        session.epoch = 0
        session.global_step = 0
        session._objects = {"pipeline_runtime": runtime, "pipeline_group": None}
        session._boundaries = []
        session._checkpoint_manager = None
        session._rebuild_callback = None
        session.apply_fluid_state = lambda fs: None

        # Synthetic loss event: rank 1 is the failed one. The planner picks
        # a ``pipeline_parallel:migrate`` candidate that drops rank 1 and
        # redistributes its layers to surviving ranks via MIGRATE_PP_LAYERS.
        victim = 1
        event = fluid.ResourceEvent.loss(str(victim))
        decision = fluid.recover(
            state,
            event,
            backend_features={"pipeline_p2p"},
        )
        emit(results_path, rank, phase="planned",
             plan_id=decision.plan.id, action=decision.plan.action,
             cert_ok=decision.plan.certificate.ok,
             ops=[op.kind.value if hasattr(op.kind, "value") else op.kind
                  for op in decision.plan.ops])

        if "pipeline_parallel:migrate" not in decision.plan.id:
            emit(results_path, rank, phase="error",
                 reason=f"planner did not pick PP migrate; got {decision.plan.id}")
            return

        # Execute the plan. The executor will hit _migrate_pp_layers, which
        # calls runtime.migrate_to() — real NCCL send/recv per layer.
        executor = RecoveryPlanExecutor(session=session)
        # Ranks not in survivors don't contribute to send/recv on layers
        # they don't own; the seam handles asymmetric participation.
        record = executor.execute(decision.plan)

        # Find the MIGRATE_PP_LAYERS op record.
        migrate_op_record = next(
            (o for o in record.ops if o.kind == fluid.OpKind.MIGRATE_PP_LAYERS.value),
            None,
        )
        emit(results_path, rank, phase="executed",
             committed=record.committed,
             migrate_status=migrate_op_record.status if migrate_op_record else None,
             migrate_detail={k: v for k, v in (migrate_op_record.detail or {}).items()
                             if k in {"moves", "bytes_sent", "bytes_recvd",
                                      "new_assignment"}}
             if migrate_op_record else None)

        # Post-migration fingerprints. The new owner of each migrated layer
        # should have the same per-layer sum as the old owner had pre-migration.
        post_sums = _layer_param_sum(runtime)
        emit(results_path, rank, phase="post_sums", sums=post_sums,
             assignment=list(runtime.current_assignment))

        emit(results_path, rank, phase="finished")
    except Exception as exc:
        emit(results_path, rank, phase="error", error=str(exc),
             tb=traceback.format_exc())
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--world-size", type=int, default=4)
    p.add_argument("--results", required=True)
    p.add_argument("--master-port", type=int, default=29850)
    args = p.parse_args()
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text("")
    mp.spawn(
        worker,
        args=(args.world_size, args.results, args.master_port),
        nprocs=args.world_size,
        join=True,
    )


if __name__ == "__main__":
    main()
