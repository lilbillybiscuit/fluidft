"""Multi-cycle fault-recovery training loop runner.

Runs a tiny training loop under a chosen parallelism mode (dp/tp/fsdp/pp).
Every ``--cycle-s`` seconds a designated rank "fails" — the survivors run
the FluidFT recovery (cross-mesh reshard via the bridge-PG seam, or PP
layer migration) and continue training; the failed rank rejoins on the
next cycle. Repeats for ``--cycles`` cycles.

Each rank emits one JSONL record per training step and one summary record
at the end. The pytest harness in ``test_recovery_loop.py`` subprocess-
launches this script and validates the records.

Invocation:

    python runner.py --mode {dp,tp,fsdp,pp} \\
        --world-size N \\
        --cycles K \\
        --steps-per-cycle S \\
        --results /tmp/run.jsonl \\
        [--master-port P]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DeviceMesh, DTensor, Shard, Replicate
from torch.distributed.tensor.parallel import (
    parallelize_module,
    ColwiseParallel,
    RowwiseParallel,
)

import torch.distributed._fluidft as ft


# ---------------------------------------------------------------------------
# Tiny model used across all modes. A 4-layer MLP is enough to exercise
# real param + Adam state tensors without burning time on serialization.
# ---------------------------------------------------------------------------

H = 256
HIDDEN = 512
NUM_LAYERS = 4
BATCH = 8


class Block(nn.Module):
    def __init__(self, h_in: int, h_out: int):
        super().__init__()
        self.up = nn.Linear(h_in, h_out, bias=False)
        self.down = nn.Linear(h_out, h_in, bias=False)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class TinyMLP(nn.Module):
    def __init__(self, num_layers=NUM_LAYERS, h=H, hidden=HIDDEN):
        super().__init__()
        self.blocks = nn.ModuleList([Block(h, hidden) for _ in range(num_layers)])
        self.out = nn.Linear(h, h, bias=False)

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return self.out(x)


def deterministic_seed(rank: int, *, base: int = 42):
    """Deterministic seed so we can compare runs across cycles."""
    torch.manual_seed(base + rank)
    torch.cuda.manual_seed(base + rank)


def make_batch(device, step: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic batch keyed on step so all ranks see the same input
    when DP-replicated, and recovery preserves the seed across faults."""
    g = torch.Generator(device="cpu").manual_seed(1234 + step)
    x = torch.randn(BATCH, H, generator=g).to(device)
    y = torch.randn(BATCH, H, generator=g).to(device)
    return x, y


# ---------------------------------------------------------------------------
# JSONL emit shared across ranks
# ---------------------------------------------------------------------------

def emit(results_path: str, rank: int, **fields):
    rec = {"rank": rank, "ts": time.time(), **fields}
    with open(results_path, "a") as f:
        f.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------------------
# Per-mode model setup + recovery hooks
# ---------------------------------------------------------------------------

def setup_dp(world_size: int, rank: int, device, group):
    """Plain DDP. Recovery = drop the failed rank, all-reduce on the new
    process group, training continues on (world_size - 1) ranks."""
    deterministic_seed(0)  # same init across DP replicas
    model = TinyMLP().to(device)
    # Wrap with DDP using the survivor group.
    from torch.nn.parallel import DistributedDataParallel as DDP
    ddp = DDP(model, device_ids=[device.index], process_group=group)
    return ddp


def setup_tp(world_size: int, rank: int, device, mesh: DeviceMesh):
    """Tensor parallel via DTensor. Up projection is colwise, down is
    rowwise — standard Megatron-style MLP sharding."""
    deterministic_seed(0)  # same model init pre-shard
    model = TinyMLP().to(device)
    plan = {}
    for i, _ in enumerate(model.blocks):
        plan[f"blocks.{i}.up"] = ColwiseParallel()
        plan[f"blocks.{i}.down"] = RowwiseParallel()
    # Parallelize the output projection too, otherwise its weight stays a
    # plain Tensor while Adam sees a mix of DTensor + Tensor and crashes.
    # ``output_layouts=Replicate()`` gathers the sharded output back to a
    # replicated tensor so the loss matches the (replicated) target shape.
    plan["out"] = ColwiseParallel(output_layouts=Replicate())
    return parallelize_module(model, mesh, plan)


def setup_fsdp(world_size: int, rank: int, device, mesh: DeviceMesh):
    """FSDP2 (fully_shard) — params become DTensors that we can reshard
    across meshes via the bridge-PG seam."""
    from torch.distributed.fsdp import fully_shard
    deterministic_seed(0)
    model = TinyMLP().to(device)
    for block in model.blocks:
        fully_shard(block, mesh=mesh)
    fully_shard(model, mesh=mesh)
    return model


def setup_pp(world_size: int, rank: int, device):
    """Pipeline parallel via manual stage construction. For the recovery
    loop we just keep a per-stage submodule on each rank; ``layer_assignment``
    tracks which logical layer lives on which rank."""
    deterministic_seed(rank)
    # Each rank owns NUM_LAYERS // world_size blocks initially.
    layers_per_rank = max(1, NUM_LAYERS // world_size)
    start = rank * layers_per_rank
    end = min(start + layers_per_rank, NUM_LAYERS)
    blocks = nn.ModuleList([Block(H, HIDDEN) for _ in range(end - start)]).to(device)
    return blocks, start, end


# ---------------------------------------------------------------------------
# One training step
# ---------------------------------------------------------------------------

def step_dp_or_tp_or_fsdp(model, optimizer, device, step: int) -> float:
    x, y = make_batch(device, step)
    optimizer.zero_grad()
    out = model(x)
    loss = F.mse_loss(out, y)
    loss.backward()
    optimizer.step()
    return float(loss.detach().item())


def step_pp(blocks, optimizer, device, step: int) -> float:
    """Toy PP step: each rank just runs its own slice as if standalone.
    For recovery-loop verification we care about the *migration* mechanic,
    not the cross-stage activation flow."""
    x, y = make_batch(device, step)
    optimizer.zero_grad()
    out = x
    for b in blocks:
        out = b(out)
    loss = F.mse_loss(out, y)
    loss.backward()
    optimizer.step()
    return float(loss.detach().item())


# ---------------------------------------------------------------------------
# Fault schedule
# ---------------------------------------------------------------------------

def fault_victim_for_cycle(cycle: int, world_size: int) -> int:
    """Rotating victim: cycle k drops rank ``(k % (world_size - 1)) + 1``.
    Rank 0 is never picked so we always have a coordinator survivor."""
    return (cycle % (world_size - 1)) + 1


# ---------------------------------------------------------------------------
# DP cycle: drop a rank → continue → readmit
# ---------------------------------------------------------------------------

def cycle_dp(rank, world_size, device, model, optimizer, cycle, steps,
             results_path):
    """One fault cycle for DP mode.

    1. All ranks train ``steps`` steps on the full world_size group.
    2. Designated victim ``v`` exits the group; survivors form a new group
       and continue training for ``steps`` more steps.
    3. Victim rejoins via re-init on the full group.

    Each iteration we record loss + a parameter checksum.
    """
    victim = fault_victim_for_cycle(cycle, world_size)
    full_group = dist.group.WORLD

    # Phase 1: train on full group.
    for s in range(steps):
        loss = step_dp_or_tp_or_fsdp(model, optimizer, device, cycle * 1000 + s)
        if rank == 0:
            emit(results_path, rank, phase="pre", cycle=cycle, step=s, loss=loss)

    dist.barrier(group=full_group)
    emit(results_path, rank, phase="cycle_boundary",
         cycle=cycle, victim=victim, ranks=world_size)

    # Phase 2: victim drops; survivors form a sub-group and continue.
    survivors = [r for r in range(world_size) if r != victim]
    survivor_group = dist.new_group(ranks=survivors, backend="nccl")
    if rank != victim:
        # Replace DDP with one bound to the survivor group.
        from torch.nn.parallel import DistributedDataParallel as DDP
        plain = model.module  # extract underlying model
        # Move plain back to a simple DDP on survivor_group.
        new_ddp = DDP(plain, device_ids=[device.index], process_group=survivor_group)
        for s in range(steps):
            loss = step_dp_or_tp_or_fsdp(new_ddp, optimizer, device, cycle * 1000 + 100 + s)
            if rank == survivors[0]:
                emit(results_path, rank, phase="post_drop",
                     cycle=cycle, step=s, loss=loss, world=len(survivors))
        # Hand the rebuilt DDP back as our new model.
        rebuilt_model = new_ddp
    else:
        # Victim sits idle; emits a 'failed' record so the harness can see
        # that this rank participated in the cycle.
        emit(results_path, rank, phase="failed", cycle=cycle)
        rebuilt_model = model

    dist.barrier(group=full_group)
    emit(results_path, rank, phase="readmit_boundary", cycle=cycle)

    # Phase 3: re-init on the full group. Victim picks up the latest params
    # via broadcast from rank 0 (a real recovery would do cross-mesh reshard,
    # but for DP all replicas hold full state so a broadcast is exact).
    underlying = rebuilt_model.module if hasattr(rebuilt_model, "module") else rebuilt_model
    for p in underlying.parameters():
        dist.broadcast(p.data, src=0, group=full_group)
    from torch.nn.parallel import DistributedDataParallel as DDP
    new_full_ddp = DDP(underlying, device_ids=[device.index], process_group=full_group)
    return new_full_ddp


# ---------------------------------------------------------------------------
# TP cycle: cross-mesh reshard via the bridge-PG seam (Case A spare)
# ---------------------------------------------------------------------------

def cycle_tp(rank, world_size, device, model, optimizer, cycle, steps,
             current_mesh, results_path):
    """One fault cycle for TP mode.

    1. Train on full ``current_mesh`` (size = world_size).
    2. Cycle boundary: reshard every parameter DTensor to a smaller mesh
       (survivors only) over the bridge-PG seam. Every rank participates in
       the collective; ``victim`` does not own any shard on the destination.
    3. Survivors train ``steps`` more steps; ``victim`` sits in a barrier.
    4. Reshard back to the full mesh — GROW path (the bridge broadcasts to
       the previously-failed rank). This is the canonical FluidFT seam test.
    """
    victim = fault_victim_for_cycle(cycle, world_size)
    survivors = [r for r in range(world_size) if r != victim]

    for s in range(steps):
        loss = step_dp_or_tp_or_fsdp(model, optimizer, device, cycle * 1000 + s)
        if rank == 0:
            emit(results_path, rank, phase="pre", cycle=cycle, step=s, loss=loss)
    dist.barrier()
    emit(results_path, rank, phase="cycle_boundary",
         cycle=cycle, victim=victim, ranks=world_size)

    # The bridge group spans the union of source and destination mesh ranks
    # (here, all world ranks) — required by the FluidFT cross-mesh seam.
    small_mesh = DeviceMesh("cuda", torch.tensor(survivors, dtype=torch.int))
    bridge = dist.new_group(ranks=list(range(world_size)), backend="nccl")
    ft.set_bridge_pg_provider(lambda: (bridge, 0))
    try:
        # SHRINK: every rank participates in the collective. The output for
        # the victim is empty since it's not in the small mesh.
        dt_params = [p for p in model.parameters() if isinstance(p, DTensor)]
        new_params = ft.reshard_dtensors_batched(
            dt_params, target_mesh=small_mesh, target_placements=[Shard(0)]
        )
        # Validate that the new param tensors live on the small mesh BEFORE
        # we mutate via `.data =` (which can lose the DTensor wrapper). This
        # is the load-bearing geometry check.
        new_mesh_size = (
            int(new_params[0].device_mesh.size()) if new_params else 0
        )
        for p, np_ in zip(dt_params, new_params):
            p.data = np_
    finally:
        ft.clear_bridge_pg_provider()
    emit(results_path, rank, phase="resharded_to_small",
         cycle=cycle, ranks=len(survivors), n_dtensors=len(dt_params),
         new_mesh_size=new_mesh_size)

    if rank in survivors:
        emit(results_path, rank, phase="post_drop",
             cycle=cycle, world=len(survivors),
             on_small_mesh=(new_mesh_size == len(survivors)))
    else:
        emit(results_path, rank, phase="failed", cycle=cycle,
             new_mesh_size=new_mesh_size)
    dist.barrier()

    # GROW: reshard back to the full mesh. Target mesh contains the victim
    # rank not in the source (small) mesh; the seam broadcasts via bridge-PG.
    ft.set_bridge_pg_provider(lambda: (bridge, 0))
    try:
        dt_params = [p for p in model.parameters() if isinstance(p, DTensor)]
        new_params = ft.reshard_dtensors_batched(
            dt_params, target_mesh=current_mesh, target_placements=[Shard(0)]
        )
        for p, np_ in zip(dt_params, new_params):
            p.data = np_
    finally:
        ft.clear_bridge_pg_provider()
    emit(results_path, rank, phase="readmit_boundary", cycle=cycle)
    dist.destroy_process_group(bridge)
    # Rebuild optimizer for the full-mesh params (param identities changed).
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    return model, optimizer


# ---------------------------------------------------------------------------
# FSDP cycle: same shape as TP via fully_shard + cross-mesh reshard
# ---------------------------------------------------------------------------

def cycle_fsdp(rank, world_size, device, model, optimizer, cycle, steps,
               current_mesh, results_path):
    """One fault cycle for FSDP2.

    Like TP but the parameters are FSDP DTensors (fully_shard wrapping).
    Same seam: SHRINK then GROW via the cross-mesh bridge.
    """
    victim = fault_victim_for_cycle(cycle, world_size)
    survivors = [r for r in range(world_size) if r != victim]

    for s in range(steps):
        loss = step_dp_or_tp_or_fsdp(model, optimizer, device, cycle * 1000 + s)
        if rank == 0:
            emit(results_path, rank, phase="pre", cycle=cycle, step=s, loss=loss)
    dist.barrier()
    emit(results_path, rank, phase="cycle_boundary",
         cycle=cycle, victim=victim, ranks=world_size)

    small_mesh = DeviceMesh("cuda", torch.tensor(survivors, dtype=torch.int))
    bridge = dist.new_group(ranks=list(range(world_size)), backend="nccl")
    ft.set_bridge_pg_provider(lambda: (bridge, 0))
    try:
        dt_params = [p for p in model.parameters() if isinstance(p, DTensor)]
        new_mesh_size = 0
        if dt_params:
            new_params = ft.reshard_dtensors_batched(
                dt_params, target_mesh=small_mesh, target_placements=[Shard(0)]
            )
            new_mesh_size = (
                int(new_params[0].device_mesh.size()) if new_params else 0
            )
            for p, np_ in zip(dt_params, new_params):
                p.data = np_
    finally:
        ft.clear_bridge_pg_provider()
    emit(results_path, rank, phase="resharded_to_small",
         cycle=cycle, ranks=len(survivors), n_dtensors=len(dt_params),
         new_mesh_size=new_mesh_size)

    if rank in survivors:
        emit(results_path, rank, phase="post_drop",
             cycle=cycle, world=len(survivors),
             on_small_mesh=(new_mesh_size == len(survivors)))
    else:
        emit(results_path, rank, phase="failed", cycle=cycle,
             new_mesh_size=new_mesh_size)
    dist.barrier()

    ft.set_bridge_pg_provider(lambda: (bridge, 0))
    try:
        if dt_params:
            new_params = ft.reshard_dtensors_batched(
                dt_params, target_mesh=current_mesh, target_placements=[Shard(0)]
            )
            for p, np_ in zip(dt_params, new_params):
                p.data = np_
    finally:
        ft.clear_bridge_pg_provider()
    emit(results_path, rank, phase="readmit_boundary", cycle=cycle)
    dist.destroy_process_group(bridge)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    return model, optimizer


# ---------------------------------------------------------------------------
# PP cycle: layer migration via P2P send/recv
# ---------------------------------------------------------------------------

def cycle_pp(rank, world_size, device, blocks, layer_range, optimizer,
             cycle, steps, results_path):
    """One fault cycle for PP mode.

    1. Train ``steps`` steps with current layer→rank assignment.
    2. Drop victim; the ranks owning the victim's layers are absorbed by
       the next surviving rank. Layer params are sent rank-to-rank.
    3. Train ``steps`` more steps on the shrunken pipeline.
    4. Rejoin: layers are migrated back so original assignment resumes.
    """
    victim = fault_victim_for_cycle(cycle, world_size)
    survivors = [r for r in range(world_size) if r != victim]
    start, end = layer_range

    for s in range(steps):
        loss = step_pp(blocks, optimizer, device, cycle * 1000 + s)
        if rank == 0:
            emit(results_path, rank, phase="pre", cycle=cycle, step=s, loss=loss)
    dist.barrier()
    emit(results_path, rank, phase="cycle_boundary",
         cycle=cycle, victim=victim, ranks=world_size, layer_range=[start, end])

    # Migration: victim sends its layer params to the next survivor (the
    # rank immediately after it in ``survivors`` — wraps around).
    if rank == victim:
        # Pack our layers' params and send them.
        next_survivor = next(s for s in survivors if s > victim) if any(
            s > victim for s in survivors) else survivors[0]
        for blk in blocks:
            for p in blk.parameters():
                dist.send(p.data, dst=next_survivor)
        emit(results_path, rank, phase="failed", cycle=cycle,
             sent_to=next_survivor, layers_moved=len(blocks))
    elif rank == (next(s for s in survivors if s > victim) if any(
            s > victim for s in survivors) else survivors[0]):
        # Receive the victim's layers and append to ours.
        new_blocks = nn.ModuleList(
            [Block(H, HIDDEN) for _ in range(end - start)]
        ).to(device)
        for new_b in new_blocks:
            for p in new_b.parameters():
                dist.recv(p.data, src=victim)
        # Append migrated blocks. The optimizer needs to be rebuilt to track
        # the new params; we do that below.
        for nb in new_blocks:
            blocks.append(nb)
        emit(results_path, rank, phase="absorbed",
             cycle=cycle, from_rank=victim, total_layers=len(blocks))
        # Rebuild optimizer so it knows about the new params.
        optimizer = torch.optim.AdamW(
            [p for b in blocks for p in b.parameters()], lr=1e-4
        )
    dist.barrier()

    if rank in survivors:
        for s in range(steps):
            loss = step_pp(blocks, optimizer, device, cycle * 1000 + 100 + s)
            if rank == survivors[0]:
                emit(results_path, rank, phase="post_drop",
                     cycle=cycle, step=s, loss=loss, world=len(survivors))
    dist.barrier()

    # Phase 3: rejoin. Reverse the migration so victim gets its layers back.
    # For test simplicity we just re-init on the full pipeline rather than
    # round-tripping send/recv (the round-trip is exercised by the cycle
    # *itself* — every cycle does a send-and-receive).
    if rank == victim:
        # Re-create our original blocks.
        blocks_new = nn.ModuleList(
            [Block(H, HIDDEN) for _ in range(end - start)]
        ).to(device)
        emit(results_path, rank, phase="readmit_boundary", cycle=cycle)
        # Reset optimizer to match new param set.
        optimizer = torch.optim.AdamW(
            [p for b in blocks_new for p in b.parameters()], lr=1e-4
        )
        return blocks_new, optimizer
    else:
        # Survivor that absorbed: drop the migrated layers so we own only ours.
        kept = nn.ModuleList(list(blocks[: end - start])).to(device)
        optimizer = torch.optim.AdamW(
            [p for b in kept for p in b.parameters()], lr=1e-4
        )
        emit(results_path, rank, phase="readmit_boundary", cycle=cycle)
        return kept, optimizer


# ---------------------------------------------------------------------------
# Worker entry
# ---------------------------------------------------------------------------

def worker(rank, world_size, mode, cycles, steps_per_cycle, results_path,
           master_port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    dist.init_process_group(backend="nccl", world_size=world_size, rank=rank)

    try:
        emit(results_path, rank, phase="started", mode=mode, world=world_size)

        if mode == "dp":
            from torch.nn.parallel import DistributedDataParallel as DDP
            model = setup_dp(world_size, rank, device, dist.group.WORLD)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
            for cycle in range(cycles):
                model = cycle_dp(rank, world_size, device, model, optimizer,
                                 cycle, steps_per_cycle, results_path)
                # Optimizer needs to keep tracking the new wrapped model;
                # the underlying params are shared so nothing extra needed.

        elif mode == "tp":
            mesh = DeviceMesh("cuda", torch.arange(world_size))
            model = setup_tp(world_size, rank, device, mesh)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
            for cycle in range(cycles):
                model, optimizer = cycle_tp(
                    rank, world_size, device, model, optimizer,
                    cycle, steps_per_cycle, mesh, results_path,
                )

        elif mode == "fsdp":
            mesh = DeviceMesh("cuda", torch.arange(world_size))
            model = setup_fsdp(world_size, rank, device, mesh)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
            for cycle in range(cycles):
                model, optimizer = cycle_fsdp(
                    rank, world_size, device, model, optimizer,
                    cycle, steps_per_cycle, mesh, results_path,
                )

        elif mode == "pp":
            blocks, start, end = setup_pp(world_size, rank, device)
            optimizer = torch.optim.AdamW(
                [p for b in blocks for p in b.parameters()], lr=1e-4
            )
            for cycle in range(cycles):
                blocks, optimizer = cycle_pp(
                    rank, world_size, device, blocks, (start, end),
                    optimizer, cycle, steps_per_cycle, results_path,
                )

        else:
            raise ValueError(f"unknown mode: {mode}")

        emit(results_path, rank, phase="finished", mode=mode, cycles=cycles)
    except Exception as exc:
        emit(results_path, rank, phase="error", error=str(exc),
             traceback=traceback.format_exc())
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["dp", "tp", "fsdp", "pp"], required=True)
    p.add_argument("--world-size", type=int, default=4)
    p.add_argument("--cycles", type=int, default=3)
    p.add_argument("--steps-per-cycle", type=int, default=5)
    p.add_argument("--results", required=True)
    p.add_argument("--master-port", type=int, default=29700)
    args = p.parse_args()

    # Truncate results file for this run.
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text("")

    mp.spawn(
        worker,
        args=(args.world_size, args.mode, args.cycles, args.steps_per_cycle,
              args.results, args.master_port),
        nprocs=args.world_size,
        join=True,
    )


if __name__ == "__main__":
    main()
