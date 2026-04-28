"""Shared Qwen/GSM8K utilities for the fault-tolerance comparison examples."""

from __future__ import annotations

import argparse
import os
import math
from pathlib import Path
from datetime import timedelta

import pandas as pd
import torch
import torch.distributed as dist
from torch import nn

from fluidft.backend.runtime import BoundaryPhase, RecoveryEvent
from fluidft.control import ControlClient


DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SEED = 1234
LR = 5e-5
DTYPE = torch.bfloat16


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dataset", default="gsm8k", choices=["gsm8k"])
    parser.add_argument("--data", default=None, help="Optional local GSM8K parquet")
    parser.add_argument("--split", default="train[:128]")
    parser.add_argument("--eval-split", default="test[:32]")
    parser.add_argument("--eval-examples", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-per-rank", type=int, default=1)
    parser.add_argument("--inject-fault-step", type=int, default=-1)
    parser.add_argument("--fault-rank", type=int, default=1)
    parser.add_argument(
        "--control-url",
        default=None,
        help="Optional FluidFT coordinator URL. Defaults to FLUIDFT_CONTROL_URL.",
    )
    parser.add_argument(
        "--run-id",
        default=os.environ.get("FLUIDFT_RUN_ID", "default"),
        help="Coordinator run id. Defaults to FLUIDFT_RUN_ID.",
    )


def init_runtime(*, init_process_group: bool = True) -> tuple[int, int, int, torch.device]:
    if "RANK" not in os.environ:
        raise RuntimeError("run this script with torchrun or ft_launcher")

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    world = int(os.environ["WORLD_SIZE"])
    cuda_available = torch.cuda.is_available()
    cuda_count = torch.cuda.device_count()
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
    print(
        "runtime "
        f"rank={rank} local_rank={local_rank} world={world} "
        f"cuda_available={cuda_available} cuda_count={cuda_count} "
        f"cuda_visible={cuda_visible}",
        flush=True,
    )
    if cuda_available and local_rank >= cuda_count:
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} exceeds visible CUDA device count={cuda_count}"
        )

    device = torch.device(f"cuda:{local_rank}" if cuda_available else "cpu")

    if device.type == "cuda":
        torch.cuda.set_device(local_rank)
    if init_process_group:
        backend = "nccl" if device.type == "cuda" else "gloo"
        init_kwargs = {}
        if os.environ.get("FLUIDFT_EXTERNAL_TCPSTORE") == "1":
            store = dist.TCPStore(
                host_name=os.environ["MASTER_ADDR"],
                port=int(os.environ["MASTER_PORT"]),
                is_master=False,
                wait_for_workers=False,
                timeout=timedelta(
                    seconds=float(os.environ.get("FLUIDFT_TCPSTORE_TIMEOUT_SECONDS", "120"))
                ),
            )
            init_kwargs.update(store=store, rank=rank, world_size=world)
        if device.type == "cuda":
            dist.init_process_group(backend=backend, device_id=device, **init_kwargs)
        else:
            dist.init_process_group(backend=backend, **init_kwargs)
    return rank, local_rank, world, device


def shutdown_dist() -> None:
    try:
        if dist.is_initialized():
            dist.destroy_process_group()
    except Exception:
        pass


def rank0_print(rank: int, message: str) -> None:
    if rank == 0:
        print(message, flush=True)


def load_examples(args: argparse.Namespace, *, split: str | None = None) -> list[dict[str, str]]:
    if args.data is not None and split is None:
        df = pd.read_parquet(args.data)
        examples: list[dict[str, str]] = []
        for _, row in df.iterrows():
            gt_raw = row["reward_model"]["ground_truth"]
            if hasattr(gt_raw, "tolist"):
                gt_raw = gt_raw.tolist()
            if isinstance(gt_raw, (list, tuple)):
                answer = str(gt_raw[0]) if gt_raw else "0"
            else:
                answer = str(gt_raw)
            messages = list(row["prompt"])
            examples.append({"question": messages[-1]["content"], "answer": answer})
        return examples

    from datasets import load_dataset

    rows = load_dataset("gsm8k", "main", split=split or args.split)
    return [
        {"question": str(row["question"]), "answer": str(row["answer"])}
        for row in rows
    ]


def tokenize_examples(tokenizer, examples: list[dict[str, str]], max_len: int):
    input_ids, attention, labels = [], [], []
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    for example in examples:
        messages = [{"role": "user", "content": example["question"]}]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        target = f"The answer is: {example['answer']}{tokenizer.eos_token}"
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        target_ids = tokenizer.encode(target, add_special_tokens=False)

        if len(target_ids) >= max_len:
            target_ids = target_ids[:max_len]
            prompt_ids = []
        elif len(prompt_ids) + len(target_ids) > max_len:
            prompt_ids = prompt_ids[-(max_len - len(target_ids)):]

        ids = prompt_ids + target_ids
        y = [-100] * len(prompt_ids) + target_ids
        pad = max_len - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        attention.append([1] * len(ids) + [0] * pad)
        labels.append(y + [-100] * pad)

    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(attention, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


def load_model_and_data(
    args: argparse.Namespace,
    rank: int,
    device: torch.device,
    *,
    with_eval: bool = False,
):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch.manual_seed(SEED)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=DTYPE)
    model.gradient_checkpointing_enable()
    model.to(device)
    model.train()

    examples = load_examples(args)
    eval_tensors = None
    if with_eval:
        if args.data is None:
            eval_examples = load_examples(args, split=args.eval_split)
        else:
            eval_examples = examples[-max(1, args.eval_examples):]
            examples = examples[: -len(eval_examples)] or examples
        eval_examples = eval_examples[: max(1, args.eval_examples)]
    tensors = tokenize_examples(tokenizer, examples, args.max_len)
    if with_eval:
        eval_tensors = tokenize_examples(tokenizer, eval_examples, args.max_len)
        rank0_print(
            rank,
            f"loaded {len(examples)} train examples and {len(eval_examples)} eval examples "
            f"from {args.data or args.dataset}",
        )
    else:
        rank0_print(rank, f"loaded {len(examples)} real examples from {args.data or args.dataset}")
    if with_eval:
        return model, tensors, eval_tensors
    return model, tensors


def make_batch(
    tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    rank: int,
    world: int,
    step: int,
    batch_per_rank: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    input_ids, attention, labels = tensors
    n = input_ids.shape[0]
    start = (step * world * batch_per_rank + rank * batch_per_rank) % n
    idx = [(start + i) % n for i in range(batch_per_rank)]
    return {
        "input_ids": input_ids[idx].to(device),
        "attention_mask": attention[idx].to(device),
        "labels": labels[idx].to(device),
    }


def maybe_kill_for_fault(args: argparse.Namespace, rank: int, step: int) -> None:
    """Local smoke-test kill path.

    Real benchmark faults are injected by the sidecar/coordinator outside the
    trainer process. This flag remains useful for quick single-host debugging.
    """
    if step == args.inject_fault_step and rank == args.fault_rank:
        os._exit(42)


def make_control_client(args: argparse.Namespace) -> ControlClient:
    return ControlClient(args.control_url, run_id=args.run_id)


def emit_control_event(
    client: ControlClient,
    kind: str,
    *,
    rank: int,
    **payload,
) -> dict | None:
    """Best-effort telemetry for long benchmark runs."""
    if not client.enabled:
        return None
    try:
        return client.event(kind, rank=rank, **payload)
    except Exception as exc:
        if rank == 0:
            print(f"control event failed: {exc}", flush=True)
        return None


def report_step(
    client: ControlClient,
    *,
    framework: str,
    rank: int,
    world: int,
    step: int,
    loss: torch.Tensor,
) -> None:
    if rank != 0:
        return
    emit_control_event(
        client,
        "metric_step",
        rank=rank,
        framework=framework,
        world=world,
        step=step,
        loss=float(loss.detach().cpu()),
    )


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    rank: int,
    world: int,
    batch_per_rank: int,
    device: torch.device,
    max_batches: int = 2,
    process_group=None,
) -> dict[str, float]:
    """Evaluate the same supervised token objective on a held-out slice."""

    was_training = model.training
    model.eval()
    losses: list[torch.Tensor] = []
    correct = torch.tensor(0.0, device=device)
    total = torch.tensor(0.0, device=device)
    batches = max(1, min(max_batches, math.ceil(tensors[0].shape[0] / max(1, world * batch_per_rank))))
    try:
        for eval_step in range(batches):
            batch = make_batch(
                tensors,
                rank=rank,
                world=world,
                step=eval_step,
                batch_per_rank=batch_per_rank,
                device=device,
            )
            output = model(**batch)
            losses.append(output.loss.detach())
            logits = output.logits[:, :-1, :]
            labels = batch["labels"][:, 1:]
            mask = labels.ne(-100)
            if mask.any():
                pred = logits.argmax(dim=-1)
                correct += pred.eq(labels).masked_select(mask).float().sum()
                total += mask.float().sum()
        local_loss = torch.stack(losses).mean() if losses else torch.tensor(float("nan"), device=device)
        stats = torch.stack(
            [
                local_loss.detach(),
                correct.detach(),
                total.detach(),
            ]
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=process_group)
            stats[0] /= dist.get_world_size(group=process_group)
        eval_loss = float(stats[0].cpu())
        token_accuracy = float((stats[1] / stats[2].clamp_min(1.0)).cpu())
        return {
            "eval_loss": eval_loss,
            "eval_ppl": float(math.exp(min(20.0, eval_loss))),
            "eval_token_accuracy": token_accuracy,
        }
    finally:
        if was_training:
            model.train()


def maybe_report_eval(
    client: ControlClient,
    *,
    framework: str,
    rank: int,
    world: int,
    step: int,
    model: nn.Module,
    eval_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    batch_per_rank: int,
    device: torch.device,
    eval_every: int,
    process_group=None,
) -> None:
    if eval_tensors is None or eval_every <= 0:
        return
    if (step + 1) % eval_every != 0:
        return
    metrics = evaluate_model(
        model,
        eval_tensors,
        rank=rank,
        world=world,
        batch_per_rank=batch_per_rank,
        device=device,
        process_group=process_group,
    )
    if rank != 0:
        return
    emit_control_event(
        client,
        "metric_eval",
        rank=rank,
        framework=framework,
        world=world,
        step=step,
        **metrics,
    )


def report_boundary_phase(
    client: ControlClient,
    *,
    framework: str,
    rank: int,
    phase: BoundaryPhase,
    boundary_id: str,
    step: int | None = None,
) -> None:
    if not client.enabled:
        return
    try:
        client.boundary_phase(
            rank=rank,
            phase=phase,
            boundary_id=boundary_id,
            framework=framework,
            step=step,
        )
    except Exception as exc:
        if rank == 0:
            print(f"control boundary phase failed: {exc}", flush=True)


def report_recovery_event(
    client: ControlClient,
    event: RecoveryEvent,
    *,
    rank: int,
) -> None:
    if not client.enabled:
        return
    try:
        client.recovery_event(event, rank=rank)
    except Exception as exc:
        if rank == 0:
            print(f"control recovery event failed: {exc}", flush=True)


def poll_committed_transition(
    client: ControlClient,
    *,
    after_seq: int,
    rank: int,
    transition: str | None = None,
) -> tuple[int, dict | None]:
    """Return the latest committed transition from the coordinator."""
    if not client.enabled:
        return after_seq, None
    try:
        events = client.events_after(after_seq)
    except Exception as exc:
        if rank == 0:
            print(f"control poll failed: {exc}", flush=True)
        return after_seq, None

    last_seq = after_seq
    event = None
    for candidate in events:
        last_seq = max(last_seq, int(candidate["seq"]))
        if candidate.get("kind") != "transition_committed":
            continue
        if transition is not None and candidate.get("transition") != transition:
            continue
        event = candidate
    return last_seq, event


def poll_recovery_control_event(
    client: ControlClient,
    *,
    after_seq: int,
    rank: int,
    kinds: set[str] | None = None,
) -> tuple[int, dict | None]:
    """Return the latest recovery-control event from the coordinator."""
    if not client.enabled:
        return after_seq, None
    wanted = kinds or {"recovery_requested", "transition_committed"}
    try:
        events = client.events_after(after_seq)
    except Exception as exc:
        if rank == 0:
            print(f"control poll failed: {exc}", flush=True)
        return after_seq, None

    last_seq = after_seq
    event = None
    for candidate in events:
        last_seq = max(last_seq, int(candidate["seq"]))
        if candidate.get("kind") in wanted:
            event = candidate
    return last_seq, event


def save_restart_checkpoint(
    path: Path,
    *,
    rank: int,
    step: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> None:
    dist.barrier()
    if rank == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(
            {
                "next_step": step + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
            },
            tmp,
        )
        tmp.replace(path)
    dist.barrier()


def load_restart_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> int:
    if not path.exists():
        return 0
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    return int(state["next_step"])
