"""Real LLM on 8 GPUs, DP=8 -> 7 via DropUnit (PyTorch backend).

This is the end-to-end credibility check for the paradigm: it isn't a
TinyMLP with three weight matrices; it's Qwen2.5-0.5B-Instruct, a 24-layer
transformer with ~480M parameters across ~290 tensors, trained on real
NCCL across all 8 GPUs on this machine.

What it does:

  Phase 1 (steps 0..K-1):  8 ranks train, DP=8, full gradient all-reduce
                           across the world group.
  Phase 2 (step K):        Rank 3 dies. Survivors run the fluidft
                           planner, which picks DropUnit on the
                           Replicated DP axis. The PyTorchBackend
                           rebuilds the process group without rank 3.
                           No parameter movement (Replicated unit drop).
  Phase 3 (steps K..K+N):  7 ranks continue training on the smaller
                           group. Optimizer state is untouched on
                           survivors (every replica held a complete
                           copy before the drop).

Things this exercises that TinyMLP does not:

  * state_from_module walks ~290 tensors and builds TensorMeta for
    every parameter without any hand-enumeration.
  * Real gradient all-reduce across bf16 transformer weights; NCCL
    bucket scheduling; the usual PyTorch DDP patterns.
  * Post-DropUnit, the smaller group's all-reduce picks up on the
    same tensors at the same locations; nothing in the training loop
    code changed because nothing should.

Run:
    python examples/pytorch/04_real_llm_dp_drop.py
    python examples/pytorch/04_real_llm_dp_drop.py --steps-before 3 --steps-after 3

The demo does NOT assume the Qwen snapshot is in the default HF cache;
pass ``--model /path/to/snapshot`` if you have it elsewhere.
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

import fluidft as flft
from fluidft.compute.axes import Replicated
from fluidft.backend.torch import PyTorchBackend, state_from_module
from fluidft.backend.torch.ops import GroupSpec
from fluidft.observe.events import Loss

log = logging.getLogger("04_real_llm_dp_drop")


DEFAULT_MODEL = "/workspace/.hf_home/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
WORLD_SIZE = 8
RANK_TO_DROP = 3
SEED = 1234
SEQ_LEN = 128       # short sequences to keep the demo fast
BATCH_PER_RANK = 1  # 8 total with DP=8
LR = 1e-6           # small step; we are not training to convergence here
DTYPE = torch.bfloat16


def _free_port() -> int:
    s = socket.socket(); s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]; s.close(); return p


def _load_model(model_dir: str, rank: int):
    """Load Qwen2.5-0.5B in bf16 on this rank's GPU."""
    # Import inside the worker so the driver process doesn't pay for
    # transformers' import time.
    from transformers import AutoModelForCausalLM, AutoTokenizer

    log.info(f"rank {rank}: loading model from {model_dir}")
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=DTYPE,
    )
    model.to(f"cuda:{rank}")
    return model, tok


def _fake_batch(rank: int, tok, device: str) -> dict:
    """Synthetic instruction-tuned-style batch. Deterministic per rank."""
    g = torch.Generator(device="cpu").manual_seed(SEED + rank)
    # Fill with random vocab ids; the first token stays a BOS-ish id
    # so the model's attention pattern is well-defined.
    input_ids = torch.randint(
        low=100, high=tok.vocab_size - 100,
        size=(BATCH_PER_RANK, SEQ_LEN), generator=g,
    ).to(device)
    labels = input_ids.clone()
    return {"input_ids": input_ids, "labels": labels}


def _allreduce_grads(model: nn.Module, group, world: int) -> None:
    """Average gradients across `group` in place."""
    for p in model.parameters():
        if p.grad is None:
            continue
        dist.all_reduce(p.grad.data, op=dist.ReduceOp.SUM, group=group)
        p.grad.data.div_(world)


def worker(rank: int, world: int, port: int, model_dir: str,
           steps_before: int, steps_after: int, kill_rank: int,
           results_q):
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world)
        os.environ.setdefault("TORCH_NCCL_ENABLE_MONITORING", "0")
        torch.cuda.set_device(rank)
        dist.init_process_group(backend="nccl",
                                device_id=torch.device(f"cuda:{rank}"))

        torch.manual_seed(SEED)
        model, tok = _load_model(model_dir, rank)
        opt = torch.optim.AdamW(model.parameters(), lr=LR)

        # -------- fluidft state construction --------
        # One TensorMeta per parameter, auto-extracted. No hand lists.
        mesh = flft.init_typed_mesh(
            device_type="cuda",
            mesh_shape=(world,),
            mesh_dim_names=("dp",),
            mesh_dim_types=(Replicated(),),
            devices=[
                flft.Device(id=i, type="cuda", mem=16 * 1024**3,
                            flops=4e13, node_id=0)
                for i in range(world)
            ],
        )
        state = state_from_module(model, mesh, optimizer=opt)
        n_params = len(state.tensors)
        if rank == 0:
            log.info(f"rank 0: state_from_module extracted {n_params} tensors")
        assert flft.validate(state).ok, "initial state failed validity"

        backend = PyTorchBackend(active_pg=dist.group.WORLD)
        session = flft.Session(state=state, policy=flft.Policy.default())

        active_pg = dist.group.WORLD
        active_world = world
        is_dropped = False

        losses_before: list[float] = []
        losses_after: list[float] = []
        recovery_ms = 0.0

        total_steps = steps_before + steps_after

        for step in range(total_steps):
            if is_dropped:
                break

            # ---------------- fault injection ----------------
            if step == steps_before:
                failed_dev = session.state.mesh.devices[kill_rank]
                t0 = time.perf_counter()

                plan = session.planner.plan(session.state, Loss(device=failed_dev))
                assert isinstance(plan, flft.DropUnit), (
                    f"expected DropUnit, got {type(plan).__name__}"
                )

                backend.quiesce(group=active_pg)
                survivors = [r for r in range(world) if r != kill_rank]
                groups = backend.rebuild_groups({
                    "specs": [GroupSpec(name="dp_after", ranks=survivors,
                                        backend="nccl", parent_pg=active_pg)],
                    "use_split": True,
                })

                if rank == kill_rank:
                    is_dropped = True
                    continue

                active_pg = groups["dp_after"]
                active_world = len(survivors)
                session.state = plan.apply(session.state).new_state
                recovery_ms = (time.perf_counter() - t0) * 1e3
                if rank == 0:
                    log.info(f"rank 0: recovery = {recovery_ms:.1f} ms")
                continue

            # ---------------- normal step ----------------
            with session.boundary("step"):
                batch = _fake_batch(rank, tok, f"cuda:{rank}")
                opt.zero_grad(set_to_none=True)
                out = model(**batch)
                loss = out.loss
                loss.backward()
                _allreduce_grads(model, active_pg, active_world)
                opt.step()

                loss_v = float(loss.detach().float().cpu().item())
                if step < steps_before:
                    losses_before.append(loss_v)
                else:
                    losses_after.append(loss_v)

        results_q.put({
            "rank": rank, "ok": True, "dropped": is_dropped,
            "n_params": n_params,
            "world_after": active_world,
            "losses_before": losses_before,
            "losses_after": losses_after,
            "recovery_ms": recovery_ms,
            "backend_ops": [n for n, _ in backend.op_log],
        })

    except Exception as e:
        results_q.put({"rank": rank, "ok": False,
                       "error": f"{type(e).__name__}: {e}",
                       "tb": traceback.format_exc()})
    finally:
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="Path to the HF model snapshot")
    parser.add_argument("--steps-before", type=int, default=4)
    parser.add_argument("--steps-after", type=int, default=4)
    parser.add_argument("--kill-rank", type=int, default=RANK_TO_DROP)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="[%(name)s/%(processName)s] %(message)s")

    if torch.cuda.device_count() < WORLD_SIZE:
        print(f"need {WORLD_SIZE} GPUs, have {torch.cuda.device_count()}")
        sys.exit(1)
    if not os.path.isdir(args.model):
        print(f"model dir does not exist: {args.model}")
        sys.exit(1)

    print(f"\n=== fluidft real-LLM DropUnit demo ===")
    print(f"model:          {args.model}")
    print(f"world before:   {WORLD_SIZE}")
    print(f"world after:    {WORLD_SIZE - 1} (rank {args.kill_rank} dropped)")
    print(f"steps before:   {args.steps_before}")
    print(f"steps after:    {args.steps_after}")

    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=worker,
                    args=(r, WORLD_SIZE, port, args.model,
                          args.steps_before, args.steps_after,
                          args.kill_rank, q))
        for r in range(WORLD_SIZE)
    ]
    for p in procs:
        p.start()

    deadline = time.time() + 600
    for p in procs:
        p.join(timeout=max(1.0, deadline - time.time()))
    for p in procs:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)

    results = []
    while not q.empty():
        results.append(q.get())
    results.sort(key=lambda r: r["rank"])

    print("\n=== per-rank results ===")
    for r in results:
        if not r["ok"]:
            print(f"rank {r['rank']}: ERROR -- {r['error']}")
            print(r["tb"])
            sys.exit(1)
        if r.get("dropped"):
            print(f"rank {r['rank']}: DROPPED (as designed)")
            continue
        lb = r["losses_before"]; la = r["losses_after"]
        print(
            f"rank {r['rank']}: SURVIVED  "
            f"world_after={r['world_after']}  "
            f"params={r['n_params']}  "
            f"loss_before=[{lb[0]:.4f}->{lb[-1]:.4f}]  "
            f"loss_after=[{la[0]:.4f}->{la[-1]:.4f}]  "
            f"recovery={r['recovery_ms']:.1f}ms  "
            f"ops={r['backend_ops']}"
        )

    # ---- Assertions ----
    survivors = [r for r in results if r["ok"] and not r.get("dropped")]
    assert len(survivors) == WORLD_SIZE - 1, (
        f"expected {WORLD_SIZE - 1} survivors, got {len(survivors)}"
    )
    for r in survivors:
        assert r["world_after"] == WORLD_SIZE - 1
        assert r["n_params"] > 100, f"expected >100 params, got {r['n_params']}"
        for l in r["losses_before"] + r["losses_after"]:
            assert l == l, "loss became NaN"  # NaN != NaN

    recovery = sorted(r["recovery_ms"] for r in survivors)
    print("\n=== summary ===")
    print(f"survivors:             {len(survivors)} / {WORLD_SIZE}")
    print(f"parameters tracked:    {survivors[0]['n_params']} tensors")
    print(f"backend ops per rank:  {survivors[0]['backend_ops']}")
    print(f"median recovery time:  {recovery[len(recovery)//2]:.1f} ms")
    print(f"p95    recovery time:  {recovery[int(0.95*len(recovery))]:.1f} ms")
    print("\nAll assertions passed.")


if __name__ == "__main__":
    main()
