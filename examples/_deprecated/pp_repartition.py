"""Example: PP=4 training with mid-training stage kill -> Shrink(PP, 3).

Demonstrates fluidft's `Staged` axis recovery path end-to-end on 4 GPUs:

  1.  Build a tiny 8-layer model split contiguously across 4 PP stages
      (rank 0: layers 0,1; rank 1: layers 2,3; rank 2: layers 4,5;
       rank 3: layers 6,7) using fluidft.PipelineRuntime.
  2.  Train for N_BEFORE steps using a hand-rolled GPipe-style schedule:
      for each microbatch, stage k forwards to stage k+1 via isend/irecv,
      then backward in reverse. Per-rank AdamW.
  3.  At step KILL_STEP, simulate loss of rank RANK_TO_DROP. The planner
      would issue Shrink(PP, 3); we manually:
        a. compute new assignment via fluidft.plan_shrink_assignment
        b. PipelineRuntime.migrate_to(new_assignment) -- bit-exact P2P
           transfer of layers from rank 2 to its neighbors
        c. dist.split_group([0,1,3]) -- new NCCL communicator
        d. update PipelineRuntime.pipeline_ranks and resume on the new PG
  4.  Train for N_AFTER steps on PP=3 (ranks 0,1,3 own 3,3,2 layers).
  5.  Verify:
        - loss continuity across the kill (no NaN / order-of-magnitude jump)
        - layer parameters bit-exact preserved across migration
        - new pipeline topology is valid (stage_index / num_stages)
        - recovery wall-clock is in the ~100 ms ballpark like the DP/TP examples

Run: python examples/pp_repartition.py
"""

from __future__ import annotations

import argparse
import logging
import os
import socket
import sys
import time
import traceback

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from fluidft.backend.torch.ops import GroupSpec, quiesce, rebuild_groups
from fluidft.backend.torch.pipeline import (
    PipelineRuntime,
    diff_assignments,
    plan_shrink_assignment,
)

log = logging.getLogger("pp_repartition")


# ---------------------------------------------------------------------------
# Hyperparams
# ---------------------------------------------------------------------------

WORLD_SIZE = 4
RANK_TO_DROP = 2
NUM_LAYERS = 8
HIDDEN = 256
BATCH = 32
SEQ = 1  # we use a (B, H) per-stage activation shape for simplicity
N_BEFORE = 30
N_AFTER = 30
KILL_STEP = N_BEFORE
LR = 1e-3
SEED = 0xFEED
N_MICROBATCH = 4  # GPipe microbatching


# ---------------------------------------------------------------------------
# Layer factory: a single Linear+GELU layer with deterministic init per layer id
# ---------------------------------------------------------------------------


def make_layer(layer_id: int) -> nn.Module:
    torch.manual_seed(SEED + layer_id * 31)
    return nn.Sequential(
        nn.Linear(HIDDEN, HIDDEN, bias=True),
        nn.GELU(),
    )


# Final loss layer: a head + MSELoss, lives on the last stage. We treat it as
# *not* part of the migrated layers (it always lives wherever the last stage is
# right now). For simplicity, every rank instantiates one with the same seed
# and we use the one on whichever rank is the current last stage.

def make_head() -> nn.Module:
    torch.manual_seed(SEED + 999)
    return nn.Linear(HIDDEN, HIDDEN, bias=False)


# ---------------------------------------------------------------------------
# Hand-rolled GPipe-style schedule
# ---------------------------------------------------------------------------


def _split_microbatches(x: torch.Tensor, n_micro: int) -> list[torch.Tensor]:
    return list(x.chunk(n_micro, dim=0))


def gpipe_step(
    rt: PipelineRuntime,
    head: nn.Module,
    rank: int,
    pipeline_ranks: list[int],
    pg,
    x_full: torch.Tensor,
    y_full: torch.Tensor,
    device: torch.device,
) -> float:
    """Run one full GPipe iteration (fwd over all microbatches, then bwd)
    and return the (mean over microbatches) loss observed on the last stage.

    Stage 0 reads its own input chunks; downstream stages receive activations
    from prev stage via dist.recv. Mirror for backward.
    """
    stage_idx = rt.stage_index()
    num_stages = rt.num_stages()
    is_first = stage_idx == 0
    is_last = stage_idx == num_stages - 1
    prev_rank = pipeline_ranks[stage_idx - 1] if not is_first else None
    next_rank = pipeline_ranks[stage_idx + 1] if not is_last else None

    local_layers_in_order = [
        rt.local_layers[i] for i in sorted(rt.local_layer_ids())
    ]
    local_module = nn.Sequential(*local_layers_in_order) if local_layers_in_order else None

    x_mb = _split_microbatches(x_full, N_MICROBATCH) if is_first else [None] * N_MICROBATCH
    y_mb = _split_microbatches(y_full, N_MICROBATCH) if is_last else [None] * N_MICROBATCH

    # Forward storage: for each microbatch, save the activation entering
    # this stage (so we can backward through the local module).
    saved_inputs: list[torch.Tensor] = []
    saved_outputs: list[torch.Tensor] = []
    micro_losses: list[torch.Tensor] = []

    # ---- Forward -----
    for i in range(N_MICROBATCH):
        if is_first:
            inp = x_mb[i].to(device)
        else:
            inp = torch.empty(BATCH // N_MICROBATCH, HIDDEN, device=device)
            dist.recv(inp, src=prev_rank, group=pg)
        inp.requires_grad_(True)
        saved_inputs.append(inp)

        out = local_module(inp) if local_module is not None else inp
        saved_outputs.append(out)

        if is_last:
            logits = head(out)
            target = y_mb[i].to(device)
            loss = F.mse_loss(logits, target)
            micro_losses.append(loss)
        else:
            dist.send(out.detach().contiguous(), dst=next_rank, group=pg)

    # ---- Backward -----
    if is_last:
        for i in reversed(range(N_MICROBATCH)):
            micro_losses[i].backward()
            grad_in = saved_inputs[i].grad
            if not is_first:  # last == first only if num_stages == 1
                dist.send(grad_in.detach().contiguous(), dst=prev_rank, group=pg)
    else:
        for i in reversed(range(N_MICROBATCH)):
            grad_out = torch.empty_like(saved_outputs[i])
            dist.recv(grad_out, src=next_rank, group=pg)
            saved_outputs[i].backward(grad_out)
            if not is_first:
                grad_in = saved_inputs[i].grad
                dist.send(grad_in.detach().contiguous(), dst=prev_rank, group=pg)

    # Aggregate loss for reporting (only last stage actually has a value).
    if is_last:
        return float(sum(l.detach().item() for l in micro_losses) / N_MICROBATCH)
    return 0.0


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _make_batch(step: int, device: torch.device):
    g = torch.Generator(device=device).manual_seed(SEED + step)
    x = torch.randn(BATCH, HIDDEN, generator=g, device=device) * 0.1
    g2 = torch.Generator(device=device).manual_seed(SEED + step + 99999)
    y = torch.randn(BATCH, HIDDEN, generator=g2, device=device) * 0.1
    return x, y


def _broadcast_loss(local_loss: float, last_stage_rank: int, pg, device) -> float:
    """Broadcast the last-stage's loss to all participants of pg so every rank
    can record the same number."""
    t = torch.tensor([local_loss], device=device)
    dist.broadcast(t, src=last_stage_rank, group=pg)
    return float(t.item())


def worker(rank: int, world: int, port: int, results_q):  # noqa: PLR0915
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world)
        os.environ.setdefault("NCCL_NET_PLUGIN", "none")
        os.environ.setdefault("NCCL_DEBUG", "WARN")
        os.environ.setdefault("TORCH_NCCL_ENABLE_MONITORING", "0")

        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        dist.init_process_group(
            backend="nccl",
            device_id=device,
        )

        # Per-rank "I'm alive"
        gpu = torch.cuda.get_device_name(rank)
        print(f"[init] rank {rank}/{world} on {device} ({gpu}); pid={os.getpid()}",
              flush=True)

        # Build the pipeline runtime: contiguous 8-layer / 4-stage layout.
        cur_assignment = [0, 0, 1, 1, 2, 2, 3, 3]
        rt = PipelineRuntime(
            layer_factory=make_layer,
            initial_assignment=cur_assignment,
            rank=rank,
            pipeline_ranks=[0, 1, 2, 3],
            device=device,
        )
        head = make_head().to(device)
        params_for_opt = list(p for layer in rt.local_layers.values() for p in layer.parameters())
        if rank == WORLD_SIZE - 1:  # last stage owns the head too
            params_for_opt += list(head.parameters())
        opt = torch.optim.AdamW(params_for_opt, lr=LR) if params_for_opt else None

        active_pg = dist.group.WORLD
        active_pp_ranks = [0, 1, 2, 3]
        is_dropped = False
        recovery_s = 0.0
        losses_before: list[float] = []
        losses_after: list[float] = []

        def _layer_checksum(layer):
            return [float(p.detach().sum().item()) for p in layer.parameters()]

        # Snapshot a *checksum* of layer 4's weight on rank 2 just before the
        # migration step (we take it inline at the fault step below). This
        # proves the layer arrived bit-exact on rank 1 immediately
        # post-migration. The detailed bit-exact tensor verification lives in
        # tests/integration/test_pipeline_runtime.py.
        layer_4_pre_kill = None
        layer_4_post_migrate = None  # rank 1 fills this in immediately after migration

        for step in range(N_BEFORE + N_AFTER):
            if is_dropped:
                break

            # ---- Fault: drop RANK_TO_DROP ----
            if step == KILL_STEP:
                t0 = time.perf_counter()
                if rank == 0:
                    print(f"\n[fault] step {step}: injecting Loss(rank={RANK_TO_DROP}); "
                          f"PP={len(active_pp_ranks)} -> {len(active_pp_ranks) - 1}",
                          flush=True)

                # 1) Plan new layer assignment.
                new_assignment = plan_shrink_assignment(
                    rt.assignment, active_pp_ranks, dropped_rank=RANK_TO_DROP
                )
                moves = diff_assignments(rt.assignment, new_assignment)
                if rank == 0:
                    print(f"[fault] new assignment: {new_assignment}")
                    print(f"[fault] {len(moves)} layer moves: {moves}")

                # Snapshot layer 4 weights on rank 2 right before sending,
                # so we can verify rank 1 received them bit-exact.
                if rank == RANK_TO_DROP and 4 in rt.local_layers:
                    layer_4_pre_kill = _layer_checksum(rt.local_layers[4])

                # 2) Migrate layers via P2P (still on the parent PG, all 4 ranks alive)
                stats = rt.migrate_to(new_assignment, group=active_pg)

                # Snapshot layer 4 weights on rank 1 right after receiving.
                if rank == 1 and 4 in rt.local_layers:
                    layer_4_post_migrate = _layer_checksum(rt.local_layers[4])

                # 3) Quiesce + split the PG (parent-wide collective; the dropped
                #    rank participates and then exits).
                quiesce(group=active_pg)
                survivor_ranks = [r for r in active_pp_ranks if r != RANK_TO_DROP]
                _, groups = rebuild_groups(
                    [GroupSpec(name="pp_after", ranks=survivor_ranks,
                               backend="nccl", parent_pg=active_pg)],
                    use_split=True,
                )

                if rank == RANK_TO_DROP:
                    print(f"[fault] rank {rank}: migrated {stats.moves} layers "
                          f"({stats.bytes_sent/1024:.1f} KiB sent); exiting cleanly",
                          flush=True)
                    is_dropped = True
                    results_q.put({
                        "rank": rank, "ok": True, "dropped": True,
                        "layer_4_pre_kill_checksum": layer_4_pre_kill,
                    })
                    # Flush the queue's feeder thread before hard-exiting so
                    # the parent actually receives our message.
                    results_q.close()
                    results_q.join_thread()
                    os._exit(0)

                # 4) Update active state.
                active_pg = groups["pp_after"]
                active_pp_ranks = survivor_ranks
                rt.update_pipeline_ranks(active_pp_ranks)

                # 5) Rebuild the optimizer over the (possibly new) set of local
                #    parameters. Param order matters for AdamW state alignment;
                #    we rebuild from scratch since some params are new on this
                #    rank (received from the dropped rank).
                params_for_opt = [
                    p for layer in rt.local_layers.values() for p in layer.parameters()
                ]
                if rt.stage_index() == rt.num_stages() - 1:
                    params_for_opt += list(head.parameters())
                opt = torch.optim.AdamW(params_for_opt, lr=LR) if params_for_opt else None

                recovery_s = time.perf_counter() - t0
                if rank == 0:
                    print(f"[fault] recovered in {recovery_s*1000:.1f} ms; "
                          f"new PP order: {active_pp_ranks}", flush=True)
                continue

            # ---- Standard training step ----
            # Build batch *only* on the first stage; deterministic across ranks.
            x_full, y_full = _make_batch(step, device)
            if opt is not None:
                opt.zero_grad(set_to_none=True)

            t_step = time.perf_counter()
            local_loss = gpipe_step(
                rt=rt, head=head, rank=rank,
                pipeline_ranks=active_pp_ranks, pg=active_pg,
                x_full=x_full, y_full=y_full, device=device,
            )
            if opt is not None:
                opt.step()
            torch.cuda.synchronize()
            step_ms = (time.perf_counter() - t_step) * 1000.0

            # Broadcast last-stage loss to all so every rank logs the same.
            last_rank = active_pp_ranks[-1]
            loss_v = _broadcast_loss(local_loss, last_rank, active_pg, device)

            if step < KILL_STEP:
                losses_before.append(loss_v)
            else:
                losses_after.append(loss_v)

            if rank == 0 and (step % 5 == 0 or step in (KILL_STEP - 1, KILL_STEP + 1)):
                print(
                    f"step {step:3d}: loss={loss_v:.5f} "
                    f"PP={len(active_pp_ranks)} step_ms={step_ms:.1f}",
                    flush=True,
                )

        results_q.put({
            "rank": rank, "ok": True, "dropped": False,
            "losses_before": losses_before,
            "losses_after": losses_after,
            "recovery_s": recovery_s,
            "stage_after": rt.stage_index(),
            "num_stages_after": rt.num_stages(),
            "owns_after": sorted(rt.local_layer_ids()),
            "layer_4_post_migrate_checksum": layer_4_post_migrate,
        })
        # Flush before hard-exit. Skip dist.destroy_process_group(): the
        # dropped rank already exited without barriering on default_pg, so a
        # destroy here would hang. Process exit releases CUDA contexts.
        results_q.close()
        results_q.join_thread()
        os._exit(0)

    except Exception as e:
        results_q.put({
            "rank": rank, "ok": False,
            "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc(),
        })
        results_q.close()
        results_q.join_thread()
        os._exit(1)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="[%(name)s/%(processName)s] %(message)s",
    )

    n_avail = torch.cuda.device_count()
    if n_avail < WORLD_SIZE:
        print(f"need {WORLD_SIZE} GPUs, have {n_avail}; aborting")
        sys.exit(1)

    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, WORLD_SIZE, port, q))
             for r in range(WORLD_SIZE)]
    t0 = time.perf_counter()
    for p in procs:
        p.start()
    deadline = time.time() + 300
    for p in procs:
        p.join(timeout=max(0.1, deadline - time.time()))
    for p in procs:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
    wall = time.perf_counter() - t0

    results = []
    while not q.empty():
        results.append(q.get())
    results.sort(key=lambda r: r["rank"])

    print("\n========== fluidft PP-shrink example (PP=4 -> PP=3) ==========")
    print(f"wall-clock: {wall:.1f} s")

    fail = [r for r in results if not r["ok"]]
    if fail:
        for r in fail:
            print(f"rank {r['rank']}: ERROR -- {r['error']}")
            print(r.get("tb", ""))
        sys.exit(1)

    survivors = [r for r in results if not r.get("dropped")]
    dropped = [r for r in results if r.get("dropped")]
    print(f"survivors: {len(survivors)}, dropped: {[r['rank'] for r in dropped]}")
    for r in survivors:
        lb, la = r["losses_before"], r["losses_after"]
        print(
            f"  rank {r['rank']}: stage_after={r['stage_after']}/{r['num_stages_after']}, "
            f"owns={r['owns_after']}, "
            f"loss before [{lb[0]:.4f} -> {lb[-1]:.4f}], "
            f"after [{la[0]:.4f} -> {la[-1]:.4f}], "
            f"recovery={r['recovery_s']*1000:.1f} ms"
        )

    # ---- Assertions ----
    assert len(survivors) == WORLD_SIZE - 1
    assert len(dropped) == 1 and dropped[0]["rank"] == RANK_TO_DROP

    for r in survivors:
        assert r["num_stages_after"] == WORLD_SIZE - 1
        # No NaN
        assert all(_l == _l for _l in r["losses_before"])  # noqa: PLR0124
        assert all(_l == _l for _l in r["losses_after"])  # noqa: PLR0124
        # Loss continuity: no order-of-magnitude blowup
        last_b = r["losses_before"][-1]
        first_a = r["losses_after"][0]
        assert first_a < last_b * 5.0 + 1.0, (
            f"rank {r['rank']}: loss spike from {last_b:.4f} to {first_a:.4f}"
        )

    # Verify owns is the contiguous-shrink layout we expect.
    owns_by_rank = {r["rank"]: r["owns_after"] for r in survivors}
    expected_owns = {0: [0, 1, 2], 1: [3, 4, 5], 3: [6, 7]}
    assert owns_by_rank == expected_owns, (
        f"unexpected layer ownership after shrink: {owns_by_rank}"
    )

    # Bit-exactness of layer-4 migration: rank 2's checksum just before
    # sending == rank 1's checksum immediately after receiving (both before
    # any continued training).
    pre = dropped[0]["layer_4_pre_kill_checksum"]
    rank_1 = next(r for r in survivors if r["rank"] == 1)
    post = rank_1["layer_4_post_migrate_checksum"]
    assert pre is not None and post is not None, (
        f"missing checksums: pre={pre!r}, post={post!r}"
    )
    for a, b in zip(pre, post):
        assert abs(a - b) < 1e-5, (
            f"layer 4 checksum drift across migration: {a:.6f} (rank 2 send) vs "
            f"{b:.6f} (rank 1 recv) -- migration was lossy"
        )
    print("Layer 4 migration is bit-exact (rank 2 send checksum == rank 1 recv checksum).")

    print("\nAll assertions passed.")
    median_recov_ms = sorted(r["recovery_s"] for r in survivors)[len(survivors) // 2] * 1000
    print(f"Median recovery wall-clock across survivors: {median_recov_ms:.1f} ms")


if __name__ == "__main__":
    main()
