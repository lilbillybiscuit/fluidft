"""Cascading rank loss: DP=8 → 7 → 6 → 5 → 4 via four sequential DropUnits.

Extends ``05_qwen_finetune_gsm8k.py``: same Qwen2.5-0.5B SFT on GSM8K,
but this time four separate rank-loss events fire during training.
Each is absorbed by the same fluidft ``DropUnit`` path; the training
state shrinks continuously and the surviving ranks keep optimizing.

Scenario:
  steps 0..9    DP=8
  step  10      rank 3 dies      -> DP=7
  steps 10..19  DP=7
  step  20      rank 5 dies      -> DP=6
  steps 20..29  DP=6
  step  30      rank 7 dies      -> DP=5
  steps 30..39  DP=5
  step  40      rank 6 dies      -> DP=4
  steps 40..49  DP=4

What to look for:
  * `planner chose DropUnit` four times, each on the smaller state.
  * Recovery times of ~100 ms per transition (ncclCommSplit fast path).
  * Loss stays numerically stable (no NaN, no order-of-magnitude jumps)
    across every transition.
  * After the 4th fault, 4 ranks survive and fine-tuning continues.

Run:
    python examples/pytorch/06_qwen_cascade_8_to_4.py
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
from fluidft.backend.torch.ops import GroupSpec
from fluidft.observe.events import Loss

log = logging.getLogger("06_qwen_cascade")


DEFAULT_MODEL = "/workspace/.hf_home/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
DEFAULT_DATA  = "/home/ubuntu/csproj_temp/verl/examples/fluidft/data/smoke_gsm8k/train.parquet"

WORLD_SIZE = 8
# (kill_step, rank_to_kill) pairs, in order.
FAULT_SCHEDULE = [
    (10, 3),
    (20, 5),
    (30, 7),
    (40, 6),
]
TOTAL_STEPS = 50
MAX_SEQ_LEN = 256
BATCH_PER_RANK = 2
LR = 5e-5
SEED = 1234
DTYPE = torch.bfloat16


def _free_port() -> int:
    s = socket.socket(); s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]; s.close(); return p


def _allreduce_grads(model: nn.Module, group, world: int) -> None:
    for p in model.parameters():
        if p.grad is None:
            continue
        dist.all_reduce(p.grad.data, op=dist.ReduceOp.SUM, group=group)
        p.grad.data.div_(world)


def _build_training_examples(df: pd.DataFrame) -> list[dict]:
    examples = []
    for _, row in df.iterrows():
        prompt_msgs = list(row["prompt"])
        gt_raw = row["reward_model"]["ground_truth"]
        if hasattr(gt_raw, "tolist"):
            gt_raw = gt_raw.tolist()
        if isinstance(gt_raw, (list, tuple)):
            gt = str(gt_raw[0]) if gt_raw else "0"
        else:
            gt = str(gt_raw)
        examples.append({"messages": prompt_msgs,
                         "target": f"The answer is: {gt}."})
    return examples


def _tokenize(tok, examples: list[dict], max_len: int):
    inp, att, lab = [], [], []
    for ex in examples:
        prompt_text = tok.apply_chat_template(ex["messages"], tokenize=False,
                                              add_generation_prompt=True)
        pids = tok.encode(prompt_text, add_special_tokens=False)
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
           max_len: int, total_steps: int, schedule: list, results_q):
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
        examples = _build_training_examples(df)
        in_cpu, att_cpu, lab_cpu = _tokenize(tok, examples, max_len)

        # fluidft state
        mesh = flft.init_typed_mesh(
            device_type="cuda",
            mesh_shape=(world,),
            mesh_dim_names=("dp",),
            mesh_dim_types=(Replicated(),),
            devices=[flft.Device(id=i, type="cuda", mem=16 * 1024**3,
                                 flops=4e13, node_id=0) for i in range(world)],
        )
        state = state_from_module(model, mesh, optimizer=opt)
        assert flft.validate(state).ok

        backend = PyTorchBackend(active_pg=dist.group.WORLD)
        session = flft.Session(state=state, policy=flft.Policy.default())

        active_pg = dist.group.WORLD
        active_ranks = list(range(world))
        active_world = world
        is_dropped = False
        my_losses: list[tuple[int, float]] = []  # list of (step, loss)
        recoveries_ms: list[tuple[int, int, float]] = []  # (step, new_world, ms)

        # Turn the schedule into a dict for quick lookup.
        schedule_dict = {s: r for s, r in schedule}

        for step in range(total_steps):
            if is_dropped:
                break

            # ---- fault step: apply DropUnit, rebuild groups, resume ----
            if step in schedule_dict:
                kill_r = schedule_dict[step]
                if kill_r not in active_ranks:
                    raise RuntimeError(
                        f"scheduled to kill rank {kill_r} at step {step} "
                        f"but it's not in active_ranks={active_ranks}"
                    )
                failed_dev = session.state.mesh.devices[
                    active_ranks.index(kill_r)
                ]
                t0 = time.perf_counter()

                plan = session.planner.plan(
                    session.state, Loss(device=failed_dev),
                )
                assert isinstance(plan, flft.DropUnit), (
                    f"expected DropUnit, got {type(plan).__name__}"
                )

                backend.quiesce(group=active_pg)
                new_ranks = [r for r in active_ranks if r != kill_r]
                groups = backend.rebuild_groups({
                    "specs": [GroupSpec(
                        name=f"dp_after_{step}",
                        ranks=new_ranks,
                        backend="nccl",
                        parent_pg=active_pg,
                    )],
                    "use_split": True,
                })

                if rank == kill_r:
                    is_dropped = True
                    if rank == 0:
                        log.info(f"rank 0 got the drop? unexpected")
                    continue

                active_pg = groups[f"dp_after_{step}"]
                active_ranks = new_ranks
                active_world = len(active_ranks)
                session.state = plan.apply(session.state).new_state
                recovery_ms = (time.perf_counter() - t0) * 1e3
                recoveries_ms.append((step, active_world, recovery_ms))
                if rank == 0:
                    log.info(
                        f"rank 0: step {step:2d}  DROP rank {kill_r}  "
                        f"-> DP={active_world}  recovery={recovery_ms:.1f} ms"
                    )
                continue

            # ---- normal step ----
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
                loss = out.loss
                loss.backward()
                _allreduce_grads(model, active_pg, active_world)
                opt.step()
                my_losses.append((step, float(loss.detach().float().cpu().item())))

        results_q.put({
            "rank": rank, "ok": True, "dropped": is_dropped,
            "world_final": active_world,
            "losses": my_losses,
            "recoveries_ms": recoveries_ms,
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
    parser.add_argument("--max-len", type=int, default=MAX_SEQ_LEN)
    parser.add_argument("--total-steps", type=int, default=TOTAL_STEPS)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="[%(name)s/%(processName)s] %(message)s",
    )

    if torch.cuda.device_count() < WORLD_SIZE:
        print(f"need {WORLD_SIZE} GPUs, have {torch.cuda.device_count()}")
        sys.exit(1)
    if not os.path.isdir(args.model) or not os.path.isfile(args.data):
        print("model or data missing"); sys.exit(1)

    print("\n=== fluidft: Qwen cascade 8 -> 7 -> 6 -> 5 -> 4 ===")
    print(f"total steps = {args.total_steps}; schedule: {FAULT_SCHEDULE}")
    print()

    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=worker,
                    args=(r, WORLD_SIZE, port, args.model, args.data,
                          args.max_len, args.total_steps, FAULT_SCHEDULE, q))
        for r in range(WORLD_SIZE)
    ]
    t_start = time.time()
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=1200)
    for p in procs:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
    wall = time.time() - t_start

    results = []
    while not q.empty():
        results.append(q.get())
    results.sort(key=lambda r: r["rank"])

    print("\n=== per-rank results ===")
    killed = {r for _, r in FAULT_SCHEDULE}
    for r in results:
        if not r["ok"]:
            print(f"rank {r['rank']}: ERROR -- {r['error']}")
            print(r["tb"]); sys.exit(1)
        if r.get("dropped"):
            print(f"rank {r['rank']}: DROPPED (as designed)")
            continue
        first = r["losses"][0][1] if r["losses"] else float("nan")
        last  = r["losses"][-1][1] if r["losses"] else float("nan")
        recs = ", ".join(f"step{s}:DP={w}:{ms:.0f}ms"
                         for s, w, ms in r["recoveries_ms"])
        print(
            f"rank {r['rank']}: SURVIVED  final DP={r['world_final']}  "
            f"loss {first:.4f} -> {last:.4f}  "
            f"[{recs}]"
        )

    # Assertions
    survivors = [r for r in results if r["ok"] and not r.get("dropped")]
    assert len(survivors) == WORLD_SIZE - len(FAULT_SCHEDULE), (
        f"expected {WORLD_SIZE - len(FAULT_SCHEDULE)} survivors, got {len(survivors)}"
    )
    for r in survivors:
        assert r["world_final"] == WORLD_SIZE - len(FAULT_SCHEDULE)
        for _, l in r["losses"]:
            assert l == l, "NaN loss"

    # Aggregate recovery statistics
    all_rec = [ms for r in survivors for _, _, ms in r["recoveries_ms"]]
    by_world = {}
    for r in survivors:
        for _, new_world, ms in r["recoveries_ms"]:
            by_world.setdefault(new_world, []).append(ms)

    avg_first = sum(r["losses"][0][1] for r in survivors) / len(survivors)
    avg_last = sum(r["losses"][-1][1] for r in survivors) / len(survivors)

    print("\n=== summary ===")
    print(f"wall clock:               {wall:.1f} s")
    print(f"survivors:                {len(survivors)} / {WORLD_SIZE}")
    print(f"final DP:                 {survivors[0]['world_final']}")
    print(f"all backend ops the same? "
          f"{all(r['backend_ops'] == survivors[0]['backend_ops'] for r in survivors)}")
    print(f"total DropUnits applied:  {len(FAULT_SCHEDULE)}")
    print(f"recovery latencies (ms):  median overall "
          f"{sorted(all_rec)[len(all_rec)//2]:.1f}, max {max(all_rec):.1f}")
    for new_world in sorted(by_world):
        vals = by_world[new_world]
        print(f"  -> DP={new_world}: {sum(vals)/len(vals):.1f} ms avg "
              f"across {len(vals)} survivors")
    print(f"loss  avg(first): {avg_first:.4f}")
    print(f"loss  avg(last):  {avg_last:.4f}")
    print(f"loss  decrease:   {avg_first - avg_last:+.4f}")

    print("\nAll assertions passed.")


if __name__ == "__main__":
    main()
