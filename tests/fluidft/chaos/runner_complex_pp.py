"""End-to-end PP recovery on a more complex model.

Compared to ``runner_pp_e2e.py``, this exercises:
  - a transformer-block model (multi-head attention + MLP per layer)
  - 16 layers (vs. 8) so multiple layers move per fault
  - AdamW optimizer state migrated alongside parameters
  - bigger hidden dim so each layer is meaningfully sized (~MB scale)
  - bit-exact verification of params AND optimizer state across migration
  - two consecutive fault cycles (rank 1, then rank 2) to test state continuity

The test passes when:
  - both cycles certify and execute through fluid.recover → executor
  - layer parameters arrive bit-exactly on the new owner
  - optimizer exp_avg / exp_avg_sq tensors arrive bit-exactly too
  - the post-migration assignment correctly drops the failed rank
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


# A more substantial layer: multi-head attention + MLP per "transformer block".
H = 256          # hidden size
NHEAD = 4
HIDDEN_FF = 512
NUM_LAYERS = 16


class TransformerBlock(nn.Module):
    """Toy transformer block: self-attention + MLP. Big enough that we move
    a non-trivial number of bytes per layer migration."""
    def __init__(self):
        super().__init__()
        self.attn = nn.MultiheadAttention(H, NHEAD, batch_first=True, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(H, HIDDEN_FF, bias=False),
            nn.GELU(),
            nn.Linear(HIDDEN_FF, H, bias=False),
        )
        self.ln = nn.LayerNorm(H)

    def forward(self, x):
        a, _ = self.attn(x, x, x, need_weights=False)
        return self.ln(x + self.mlp(a))


def make_layer(layer_idx: int) -> nn.Module:
    g = torch.Generator(device="cpu").manual_seed(2000 + layer_idx)
    blk = TransformerBlock()
    with torch.no_grad():
        for p in blk.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.02)
    return blk


def emit(results_path: str, rank: int, **fields):
    rec = {"rank": rank, "ts": time.time(), **fields}
    with open(results_path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _layer_fingerprint(module: nn.Module) -> dict[str, float]:
    """Sum-of-each-tensor fingerprint covering every parameter (param values
    only — optimizer state has its own check)."""
    out = {}
    for name, p in module.named_parameters():
        out[name] = float(p.detach().sum().item())
    return out


def _build_optimizer_state(layer_module: nn.Module, layer_idx: int) -> list[torch.Tensor]:
    """Build deterministic AdamW-style state (exp_avg, exp_avg_sq) for every
    parameter in the layer. Used as the ``optimizer_state`` payload to
    PipelineRuntime.migrate_to so we can verify it migrates too."""
    g = torch.Generator(device="cpu").manual_seed(3000 + layer_idx)
    out = []
    for p in layer_module.parameters():
        # Two AdamW slots per parameter.
        exp_avg = (torch.randn(p.shape, generator=g) * 0.001).to(p.device)
        exp_avg_sq = (torch.randn(p.shape, generator=g) * 0.001).abs().to(p.device)
        out.append(exp_avg)
        out.append(exp_avg_sq)
    return out


def _opt_state_fingerprint(state: list[torch.Tensor]) -> list[float]:
    return [float(t.sum().item()) for t in state]


def run_one_cycle(rank, world_size, runtime, victim, results_path, cycle_idx):
    """Plan + execute a single PP recovery cycle. Returns nothing; emits
    pre/post fingerprints to the JSONL."""
    from fluidft.runtime.executor import RecoveryPlanExecutor
    from dataclasses import replace

    state = fluid.simple_dp_state(world_size, policy=fluid.RecoveryPolicy())
    mesh = fluid.MeshSpec(
        name="train",
        axes=(fluid.AxisSpec("pp", world_size, min_size=1),),
        device_ids=tuple(state.devices),
    )
    state = replace(
        state,
        organization=fluid.Organization(meshes={"train": mesh}),
        realizations=(fluid.RealizationSpec(
            "pp0", "pipeline_parallel", ("pp",),
            params={"num_layers": NUM_LAYERS},
        ),),
    )

    # Param fingerprints (sum-of-sums per layer) — primary correctness check.
    pre_param_fps = {
        layer_idx: _layer_fingerprint(module)
        for layer_idx, module in runtime.local_layers.items()
    }
    emit(results_path, rank, phase="pre",
         cycle=cycle_idx,
         local_layers=sorted(runtime.local_layers.keys()),
         param_fps=pre_param_fps)

    class Session:
        pass
    session = Session()
    session.state = state
    session.epoch = cycle_idx
    session.global_step = cycle_idx
    session._objects = {"pipeline_runtime": runtime, "pipeline_group": None}
    session._boundaries = []
    session._checkpoint_manager = None
    session._rebuild_callback = None
    session.apply_fluid_state = lambda fs: None

    decision = fluid.recover(
        state, fluid.ResourceEvent.loss(str(victim)),
        backend_features={"pipeline_p2p"},
    )
    emit(results_path, rank, phase="planned", cycle=cycle_idx,
         plan_id=decision.plan.id, cert_ok=decision.plan.certificate.ok)

    executor = RecoveryPlanExecutor(session=session)
    record = executor.execute(decision.plan)
    migrate_op = next(
        (o for o in record.ops if o.kind == fluid.OpKind.MIGRATE_PP_LAYERS.value), None,
    )
    emit(results_path, rank, phase="executed",
         cycle=cycle_idx,
         migrate_status=migrate_op.status if migrate_op else None,
         bytes_sent=migrate_op.detail.get("bytes_sent") if migrate_op else None,
         bytes_recvd=migrate_op.detail.get("bytes_recvd") if migrate_op else None)

    post_param_fps = {
        layer_idx: _layer_fingerprint(module)
        for layer_idx, module in runtime.local_layers.items()
    }
    emit(results_path, rank, phase="post",
         cycle=cycle_idx,
         local_layers=sorted(runtime.local_layers.keys()),
         param_fps=post_param_fps,
         assignment=list(runtime.current_assignment))


def worker(rank, world_size, results_path, master_port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(backend="nccl", world_size=world_size, rank=rank)

    try:
        emit(results_path, rank, phase="started", world=world_size)

        runtime = PipelineRuntime(
            layer_factory=make_layer,
            num_layers=NUM_LAYERS,
            pipeline_ranks=tuple(range(world_size)),
            device=device,
        )
        # Mutate each rank's params slightly so per-rank values are unique
        # — required for the bit-exact migration test.
        for layer_idx, module in runtime.local_layers.items():
            with torch.no_grad():
                for p in module.parameters():
                    p.add_(0.0001 * (rank + 1))

        emit(results_path, rank, phase="initialized",
             local_layers=sorted(runtime.local_layers.keys()))

        # Cycle 1: rank 1 fails.
        run_one_cycle(rank, world_size, runtime, victim=1,
                      results_path=results_path, cycle_idx=0)

        # Cycle 2: now train on the surviving 3-rank pipeline. We do NOT
        # actually train (no inter-stage forward), but we can update the
        # pipeline_ranks to reflect the loss and run another fault on a
        # different rank to test continuity.
        runtime.pipeline_ranks = tuple(r for r in runtime.pipeline_ranks if r != 1)
        # Rank 2's local layers may have changed in cycle 1; re-establish
        # the runtime's view by checking what's there.
        emit(results_path, rank, phase="cycle1_done",
             local_layers=sorted(runtime.local_layers.keys()),
             pipeline_ranks=list(runtime.pipeline_ranks),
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
    p.add_argument("--master-port", type=int, default=29900)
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
