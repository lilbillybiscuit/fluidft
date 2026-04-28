"""Qwen2.5-0.5B fine-tune on GSM8K with fluidft fault tolerance (8 × GPU).

Real-world end-to-end demo: fine-tunes Qwen2.5-0.5B-Instruct on a small
GSM8K slice across all 8 GPUs with DP=8, deliberately kills one rank
at a chosen training step, and continues fine-tuning on DP=7 survivors
via the fluidft ``DropUnit`` transition.

Unlike ``04_real_llm_dp_drop.py`` (which used random vocab ids), this
demo:

  * Loads actual GSM8K prompts from a parquet dataset.
  * Applies the Qwen chat template and tokenizes with
    ``AutoTokenizer``.
  * Constructs training targets of the form ``The answer is: <gt>``
    and masks the prompt tokens so the causal-LM loss is computed
    only on the response.
  * Repeats the 32-prompt batch so enough gradient steps land for
    loss to visibly decrease.
  * Wires the fault-tolerance path through ``PyTorchBackend`` (Backend
    ABC) and ``Session`` (boundary management) --- the planner picks
    the transition; the backend executes it.

The dataset comes from
``verl/examples/fluidft/data/smoke_gsm8k/train.parquet`` (32 rows,
produced by ``verl/examples/fluidft/create_smoke_dataset.py``). Pass
``--data`` to point at a different parquet.

Usage:
    python examples/pytorch/05_qwen_finetune_gsm8k.py
    python examples/pytorch/05_qwen_finetune_gsm8k.py --steps-before 20 --steps-after 20
    python examples/pytorch/05_qwen_finetune_gsm8k.py --kill-rank 5

What to look for in the output:

  * ``state_from_module extracted 290 tensors`` --- metadata extraction
    from every parameter, with no hand-coded TensorMeta list.
  * ``losses_before`` decreasing across steps (real fine-tuning signal).
  * ``planner chose DropUnit`` at the kill step.
  * ``backend_ops=['quiesce', 'rebuild_groups']`` --- Layer-4 execution.
  * ``losses_after`` picks up where ``losses_before`` left off, continues
    to decrease.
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

log = logging.getLogger("05_qwen_finetune_gsm8k")


DEFAULT_MODEL = "/workspace/.hf_home/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
DEFAULT_DATA  = "/home/ubuntu/csproj_temp/verl/examples/fluidft/data/smoke_gsm8k/train.parquet"

WORLD_SIZE = 8
RANK_TO_DROP = 3
SEED = 1234
MAX_SEQ_LEN = 256
BATCH_PER_RANK = 2    # 16 total with DP=8
LR = 5e-5             # higher than the other demo; we want visible learning
DTYPE = torch.bfloat16
LOSS_ON_RESPONSE_ONLY = True


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def _build_training_examples(df: pd.DataFrame) -> list[dict]:
    """Turn each GSM8K row into an (instruction, response) pair.

    The original parquet has one chat-formatted user message per row and
    a ground-truth list. We format the response as "The answer is: <gt>."
    so the supervised signal is simple and has clear convergence.
    """
    examples = []
    for _, row in df.iterrows():
        prompt_msgs = list(row["prompt"])
        # ground_truth is a list of acceptable answers; use the first.
        gt_raw = row["reward_model"]["ground_truth"]
        # handle numpy arrays, python lists, single strings
        if hasattr(gt_raw, "tolist"):
            gt_raw = gt_raw.tolist()
        if isinstance(gt_raw, (list, tuple)):
            gt = str(gt_raw[0]) if gt_raw else "0"
        else:
            gt = str(gt_raw)
        target = f"The answer is: {gt}."
        examples.append({"messages": prompt_msgs, "target": target})
    return examples


def _tokenize_and_mask(
    tokenizer, examples: list[dict], max_len: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tokenize each (messages, target) pair and build (input_ids, attention, labels).

    The labels are -100 on prompt tokens (loss is ignored there) and
    copies of input_ids on response tokens. All sequences are padded to
    ``max_len`` with attention_mask.
    """
    input_ids_list: list[list[int]] = []
    labels_list: list[list[int]] = []
    attn_list: list[list[int]] = []

    for ex in examples:
        # Build the prompt as a string using the chat template,
        # WITHOUT a generation prompt --- we want "<user>...</user>" at the end.
        prompt_text = tokenizer.apply_chat_template(
            ex["messages"], tokenize=False, add_generation_prompt=True
        )
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        target_ids = tokenizer.encode(
            ex["target"] + tokenizer.eos_token, add_special_tokens=False
        )

        seq = prompt_ids + target_ids
        if len(seq) > max_len:
            # Truncate the prompt, keep the target intact.
            keep = max_len - len(target_ids)
            if keep <= 0:
                # target alone longer than max_len; hard-truncate target
                seq = target_ids[:max_len]
                prompt_ids = []
                target_ids = seq
            else:
                prompt_ids = prompt_ids[-keep:]
                seq = prompt_ids + target_ids

        # Labels: -100 for prompt tokens, token ids for target tokens.
        if LOSS_ON_RESPONSE_ONLY:
            labels = [-100] * len(prompt_ids) + list(target_ids)
        else:
            labels = list(seq)

        # Pad to max_len.
        pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
        pad_len = max_len - len(seq)
        input_ids_list.append(seq + [pad_id] * pad_len)
        labels_list.append(labels + [-100] * pad_len)
        attn_list.append([1] * len(seq) + [0] * pad_len)

    input_ids = torch.tensor(input_ids_list, dtype=torch.long)
    labels = torch.tensor(labels_list, dtype=torch.long)
    attn = torch.tensor(attn_list, dtype=torch.long)
    return input_ids, attn, labels


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------


def _free_port() -> int:
    s = socket.socket(); s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]; s.close(); return p


def _allreduce_grads(model: nn.Module, group, world: int) -> None:
    """Average gradients across `group` in place."""
    for p in model.parameters():
        if p.grad is None:
            continue
        dist.all_reduce(p.grad.data, op=dist.ReduceOp.SUM, group=group)
        p.grad.data.div_(world)


def _rank_batch(
    input_ids: torch.Tensor, attn: torch.Tensor, labels: torch.Tensor,
    rank: int, step: int, batch_per_rank: int, device: str,
) -> dict:
    """Pick this rank's batch for this step. Cycles through the dataset."""
    n = input_ids.shape[0]
    start = (rank * batch_per_rank + step * WORLD_SIZE * batch_per_rank) % n
    idx = [(start + i) % n for i in range(batch_per_rank)]
    return {
        "input_ids": input_ids[idx].to(device),
        "attention_mask": attn[idx].to(device),
        "labels": labels[idx].to(device),
    }


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


def worker(
    rank: int, world: int, port: int, model_dir: str, data_path: str,
    steps_before: int, steps_after: int, kill_rank: int, max_len: int,
    results_q,
):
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

        # -------- load model + tokenizer + data --------
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        # Ensure there's a pad token; Qwen sets pad_token_id but it's conventional to verify.
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        torch.manual_seed(SEED)
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=DTYPE)
        model.gradient_checkpointing_enable()
        model.to(f"cuda:{rank}")
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=LR)

        df = pd.read_parquet(data_path)
        examples = _build_training_examples(df)
        input_ids_cpu, attn_cpu, labels_cpu = _tokenize_and_mask(
            tokenizer, examples, max_len=max_len,
        )
        if rank == 0:
            log.info(
                f"rank 0: tokenized {len(examples)} examples to "
                f"(bs={len(examples)}, seq={input_ids_cpu.shape[1]})"
            )
            # Sanity print: token lengths and the fraction of non-masked labels
            n_supervised = (labels_cpu != -100).sum().item()
            n_total = labels_cpu.numel()
            log.info(
                f"rank 0: supervised tokens = {n_supervised} / {n_total} "
                f"({n_supervised / n_total * 100:.1f}%)"
            )

        # -------- fluidft state --------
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

            # ----- fault injection -----
            if step == steps_before:
                failed_dev = session.state.mesh.devices[kill_rank]
                t0 = time.perf_counter()

                plan = session.planner.plan(
                    session.state, Loss(device=failed_dev),
                )
                assert isinstance(plan, flft.DropUnit), (
                    f"expected DropUnit, got {type(plan).__name__}"
                )
                if rank == 0:
                    log.info(f"rank 0: planner chose {type(plan).__name__}")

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
                    log.info(f"rank 0: recovery = {recovery_ms:.1f} ms, "
                             f"world {world} -> {active_world}")
                continue

            # ----- normal training step (inside a boundary) -----
            with session.boundary("step"):
                batch = _rank_batch(
                    input_ids_cpu, attn_cpu, labels_cpu,
                    rank=rank, step=step, batch_per_rank=BATCH_PER_RANK,
                    device=f"cuda:{rank}",
                )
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

                if rank == 0 and step % max(1, total_steps // 10) == 0:
                    log.info(
                        f"rank 0: step {step:3d}/{total_steps} "
                        f"{'(before)' if step < steps_before else '(after) '}"
                        f"loss={loss_v:.4f}"
                    )

        # ----- report back -----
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


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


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

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="[%(name)s/%(processName)s] %(message)s",
    )

    if torch.cuda.device_count() < WORLD_SIZE:
        print(f"need {WORLD_SIZE} GPUs, have {torch.cuda.device_count()}")
        sys.exit(1)
    if not os.path.isdir(args.model):
        print(f"model dir missing: {args.model}")
        sys.exit(1)
    if not os.path.isfile(args.data):
        print(f"data parquet missing: {args.data}")
        sys.exit(1)

    print("\n=== fluidft: Qwen2.5-0.5B fine-tune + DropUnit fault injection ===")
    print(f"model:         {args.model}")
    print(f"data:          {args.data}")
    print(f"world:         {WORLD_SIZE} GPUs, DP=Replicated")
    print(f"kill rank:     {args.kill_rank} at step {args.steps_before}")
    print(f"total steps:   {args.steps_before} + {args.steps_after}")
    print(f"seq len:       {args.max_len}, batch per rank: {BATCH_PER_RANK}")
    print()

    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=worker,
                    args=(r, WORLD_SIZE, port, args.model, args.data,
                          args.steps_before, args.steps_after, args.kill_rank,
                          args.max_len, q))
        for r in range(WORLD_SIZE)
    ]
    t_start = time.time()
    for p in procs:
        p.start()
    deadline = time.time() + 900
    for p in procs:
        p.join(timeout=max(1.0, deadline - time.time()))
    for p in procs:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
    wall_clock = time.time() - t_start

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
            f"rank {r['rank']}: SURVIVED  world_after={r['world_after']}  "
            f"params={r['n_params']}  "
            f"loss_before=[{lb[0]:.4f}->{lb[-1]:.4f}]  "
            f"loss_after=[{la[0]:.4f}->{la[-1]:.4f}]  "
            f"recovery={r['recovery_ms']:.1f}ms"
        )

    # -------- assertions --------
    survivors = [r for r in results if r["ok"] and not r.get("dropped")]
    assert len(survivors) == WORLD_SIZE - 1, (
        f"expected {WORLD_SIZE - 1} survivors, got {len(survivors)}"
    )
    for r in survivors:
        assert r["world_after"] == WORLD_SIZE - 1
        for l in r["losses_before"] + r["losses_after"]:
            assert l == l, "loss became NaN"
    # Learning signal: average final vs initial across survivors.
    avg_first_before = sum(r["losses_before"][0] for r in survivors) / len(survivors)
    avg_last_after = sum(r["losses_after"][-1] for r in survivors) / len(survivors)
    decrease = avg_first_before - avg_last_after

    recovery = sorted(r["recovery_ms"] for r in survivors)

    print("\n=== summary ===")
    print(f"wall clock:             {wall_clock:.1f}s")
    print(f"survivors:              {len(survivors)} / {WORLD_SIZE}")
    print(f"parameters tracked:     {survivors[0]['n_params']} tensors")
    print(f"backend ops per rank:   {survivors[0]['backend_ops']}")
    print(f"median recovery time:   {recovery[len(recovery)//2]:.1f} ms")
    print(f"loss  avg(first-before): {avg_first_before:.4f}")
    print(f"loss  avg(last-after):   {avg_last_after:.4f}")
    print(f"loss  decrease:         {decrease:+.4f}  "
          f"{'(fine-tuning is working)' if decrease > 0.05 else '(flat; train longer)'}")
    print("\nAll assertions passed.")


if __name__ == "__main__":
    main()
