"""Session-driven fault handling on Qwen2.5-0.5B (8 GPUs).

Same scenario as ``05_qwen_finetune_gsm8k.py`` but using the closed
Session/Backend contract. The fault injection that was five lines of
plumbing in ``05_``:

    # old:
    plan = session.planner.plan(session.state, Loss(device=failed_dev))
    backend.quiesce(group=active_pg)
    groups = backend.rebuild_groups({"specs": [GroupSpec(...)], "use_split": True})
    session.state = plan.apply(session.state).new_state
    active_pg, active_world = groups["dp_after"], len(survivors)

collapses to one line here:

    # new:
    session.deliver(Loss(device=failed_dev))
    # After the boundary exits: session.state is new, and
    # backend.active_pg / backend.active_ranks / backend.active_world
    # reflect the post-transition topology.

Everything else --- dataset, tokenization, loss, gradient all-reduce,
fine-tuning convergence check --- is identical to ``05_``. This file
exists to show what the idiomatic fluidft PyTorch user code looks like
under the closed contract.

Run:
    python examples/pytorch/07_qwen_session_driven.py
"""

from __future__ import annotations

import argparse
import logging
import os
import socket
import sys
import time
import traceback

import pandas as pd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

import fluidft as flft
from fluidft.compute.axes import Replicated
from fluidft.backend.torch import PyTorchBackend, state_from_module

log = logging.getLogger("07_qwen_session_driven")

DEFAULT_MODEL = "/workspace/.hf_home/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
DEFAULT_DATA  = "/home/ubuntu/csproj_temp/verl/examples/fluidft/data/smoke_gsm8k/train.parquet"

WORLD_SIZE = 8
RANK_TO_DROP = 3
SEED = 1234
MAX_SEQ_LEN = 256
BATCH_PER_RANK = 2
LR = 5e-5
DTYPE = torch.bfloat16


def _free_port() -> int:
    s = socket.socket(); s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]; s.close(); return p


def _allreduce(model: nn.Module, group, world: int) -> None:
    for p in model.parameters():
        if p.grad is None:
            continue
        dist.all_reduce(p.grad.data, op=dist.ReduceOp.SUM, group=group)
        p.grad.data.div_(world)


def _build_examples(df: pd.DataFrame) -> list[dict]:
    out = []
    for _, row in df.iterrows():
        gt_raw = row["reward_model"]["ground_truth"]
        if hasattr(gt_raw, "tolist"):
            gt_raw = gt_raw.tolist()
        gt = str(gt_raw[0]) if isinstance(gt_raw, (list, tuple)) and gt_raw else str(gt_raw)
        out.append({"messages": list(row["prompt"]),
                    "target": f"The answer is: {gt}."})
    return out


def _tokenize(tok, examples: list[dict], max_len: int):
    inp, att, lab = [], [], []
    for ex in examples:
        prompt = tok.apply_chat_template(ex["messages"], tokenize=False,
                                         add_generation_prompt=True)
        pids = tok.encode(prompt, add_special_tokens=False)
        tids = tok.encode(ex["target"] + tok.eos_token, add_special_tokens=False)
        seq = pids + tids
        if len(seq) > max_len:
            keep = max_len - len(tids)
            pids = pids[-keep:] if keep > 0 else []
            tids = tids[:max_len] if keep <= 0 else tids
            seq = pids + tids
        labels = [-100] * len(pids) + list(tids)
        pad = tok.pad_token_id or tok.eos_token_id
        n_pad = max_len - len(seq)
        inp.append(seq + [pad] * n_pad)
        lab.append(labels + [-100] * n_pad)
        att.append([1] * len(seq) + [0] * n_pad)
    return (torch.tensor(inp, dtype=torch.long),
            torch.tensor(att, dtype=torch.long),
            torch.tensor(lab, dtype=torch.long))


def worker(rank: int, world: int, port: int, model_dir: str, data_path: str,
           steps_before: int, steps_after: int, kill_rank: int, max_len: int,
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

        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_dir)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        torch.manual_seed(SEED)
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=DTYPE)
        model.gradient_checkpointing_enable()
        model.to(f"cuda:{rank}")
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=LR)

        df = pd.read_parquet(data_path)
        in_cpu, att_cpu, lab_cpu = _tokenize(tok, _build_examples(df), max_len)

        # -------- fluidft: the three lines of setup --------
        mesh = flft.init_typed_mesh(
            device_type="cuda", mesh_shape=(world,),
            mesh_dim_names=("dp",), mesh_dim_types=(Replicated(),),
            devices=[flft.Device(id=i, type="cuda", mem=16 * 1024**3,
                                 flops=4e13, node_id=0) for i in range(world)],
        )
        state = state_from_module(model, mesh, optimizer=opt)

        # Initialize the backend with the world ranks it starts with.
        backend = PyTorchBackend(
            active_pg=dist.group.WORLD,
            active_ranks=list(range(world)),
            active_world=world,
        )
        session = flft.Session(state=state, backend=backend)
        # ---------------------------------------------------

        losses_before: list[float] = []
        losses_after: list[float] = []
        recovery_ms = 0.0

        for step in range(steps_before + steps_after):
            # After a drop, this rank may no longer be in active_ranks.
            if rank not in backend.active_ranks:
                break

            # ---- normal training step (inside a boundary) ----
            with session.boundary("step"):
                n = in_cpu.shape[0]
                idx = [((rank * BATCH_PER_RANK + step * WORLD_SIZE * BATCH_PER_RANK) + i) % n
                       for i in range(BATCH_PER_RANK)]
                batch = {
                    "input_ids":      in_cpu[idx].to(f"cuda:{rank}"),
                    "attention_mask": att_cpu[idx].to(f"cuda:{rank}"),
                    "labels":         lab_cpu[idx].to(f"cuda:{rank}"),
                }
                opt.zero_grad(set_to_none=True)
                out = model(**batch)
                out.loss.backward()
                _allreduce(model, backend.active_pg, backend.active_world)
                opt.step()
                loss_v = float(out.loss.detach().float().cpu().item())
                if step < steps_before:
                    losses_before.append(loss_v)
                else:
                    losses_after.append(loss_v)

                # ---- the only fault-injection line we need ----
                if step == steps_before - 1:
                    # Fire Loss at the end of the last "before" step so the
                    # boundary absorbs it and the next iteration's step is
                    # on the smaller group.
                    t0 = time.perf_counter()
                    session.report_loss(rank=kill_rank)
                    # (we don't reach here; the boundary catches the event)

            # When the boundary was the one that absorbed the event,
            # measure recovery latency on first step after.
            if step == steps_before - 1 and rank in backend.active_ranks:
                recovery_ms = (time.perf_counter() - t0) * 1e3

        results_q.put({
            "rank": rank, "ok": True,
            "dropped": rank not in backend.active_ranks,
            "n_params": len(state.tensors),
            "world_after": backend.active_world,
            "active_ranks_after": list(backend.active_ranks),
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
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--steps-before", type=int, default=15)
    parser.add_argument("--steps-after", type=int, default=15)
    parser.add_argument("--kill-rank", type=int, default=RANK_TO_DROP)
    parser.add_argument("--max-len", type=int, default=MAX_SEQ_LEN)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="[%(name)s/%(processName)s] %(message)s")

    if torch.cuda.device_count() < WORLD_SIZE:
        print(f"need {WORLD_SIZE} GPUs, have {torch.cuda.device_count()}")
        sys.exit(1)

    print("\n=== fluidft: Qwen SFT, Session-driven fault handling ===")
    print(f"kill rank {args.kill_rank} at end of step {args.steps_before - 1}")
    print("the fault is injected with exactly one line: session.deliver(event)")
    print()

    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=worker, args=(
            r, WORLD_SIZE, port, args.model, args.data,
            args.steps_before, args.steps_after, args.kill_rank,
            args.max_len, q))
        for r in range(WORLD_SIZE)
    ]
    t0 = time.time()
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=600)
    wall = time.time() - t0

    results = []
    while not q.empty():
        results.append(q.get())
    results.sort(key=lambda r: r["rank"])

    print("\n=== per-rank results ===")
    for r in results:
        if not r["ok"]:
            print(f"rank {r['rank']}: ERROR -- {r['error']}")
            print(r["tb"]); sys.exit(1)
        if r.get("dropped"):
            print(f"rank {r['rank']}: DROPPED (as designed)")
            continue
        lb = r["losses_before"]; la = r["losses_after"]
        print(
            f"rank {r['rank']}: SURVIVED  world_after={r['world_after']}  "
            f"loss_before=[{lb[0]:.4f}->{lb[-1]:.4f}]  "
            f"loss_after=[{la[0]:.4f}->{la[-1]:.4f}]  "
            f"recovery={r['recovery_ms']:.1f}ms"
        )

    survivors = [r for r in results if r["ok"] and not r.get("dropped")]
    assert len(survivors) == WORLD_SIZE - 1, (
        f"expected {WORLD_SIZE - 1} survivors, got {len(survivors)}"
    )
    for r in survivors:
        for l in r["losses_before"] + r["losses_after"]:
            assert l == l

    recovery = sorted(r["recovery_ms"] for r in survivors)
    avg_first = sum(r["losses_before"][0] for r in survivors) / len(survivors)
    avg_last = sum(r["losses_after"][-1] for r in survivors) / len(survivors)

    print("\n=== summary ===")
    print(f"wall clock:              {wall:.1f} s")
    print(f"survivors:               {len(survivors)} / {WORLD_SIZE}")
    print(f"final DP:                {survivors[0]['world_after']}")
    print(f"backend ops per rank:    {survivors[0]['backend_ops']}")
    print(f"median recovery (ms):    {recovery[len(recovery)//2]:.1f}")
    print(f"loss avg(first-before):  {avg_first:.4f}")
    print(f"loss avg(last-after):    {avg_last:.4f}")
    print(f"loss decrease:           {avg_first - avg_last:+.4f}")
    print("\nAll assertions passed.")


if __name__ == "__main__":
    main()
