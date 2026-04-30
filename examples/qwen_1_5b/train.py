"""Qwen 1.5B supervised fine-tuning example for the Fluid-RLC PyTorch path."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from urllib import request

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import fluidft as fluid


DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


SYNTHETIC_EXAMPLES = [
    {
        "prompt": "Explain why checkpointing matters for distributed training in one sentence.",
        "response": "Checkpointing preserves enough state to restart training after a worker or node failure.",
    },
    {
        "prompt": "Write a short status update for a recovery-aware training job.",
        "response": "The job completed its current step, saved a committed checkpoint, and all ranks remain healthy.",
    },
    {
        "prompt": "What should a sampler preserve when a data-parallel job is restarted?",
        "response": "It should preserve or replay the data order so examples are not silently skipped or duplicated.",
    },
    {
        "prompt": "Name two recovery actions a distributed training runtime might choose.",
        "response": "It might rebalance work across surviving ranks or restore the latest committed checkpoint.",
    },
]


class TokenizedTextDataset:
    def __init__(self, tokenizer, examples: list[dict[str, str]], max_len: int) -> None:
        self.rows = []
        for item in examples:
            text = format_example(tokenizer, item["prompt"], item["response"])
            encoded = tokenizer(
                text,
                max_length=max_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            labels = encoded["input_ids"].clone()
            labels[encoded["attention_mask"] == 0] = -100
            self.rows.append(
                {
                    "input_ids": encoded["input_ids"].squeeze(0),
                    "attention_mask": encoded["attention_mask"].squeeze(0),
                    "labels": labels.squeeze(0),
                }
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        return self.rows[idx]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("MODEL_NAME", DEFAULT_MODEL))
    parser.add_argument("--policy", default="examples/qwen_1_5b/policy.yaml")
    parser.add_argument("--output-dir", default="runs/qwen_1_5b/local")
    parser.add_argument("--data-jsonl", help="Optional JSONL with prompt/response rows.")
    parser.add_argument("--steps", type=int, default=int(os.environ.get("STEPS", "8")))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("BATCH_SIZE", "1")))
    parser.add_argument("--max-len", type=int, default=int(os.environ.get("MAX_LEN", "256")))
    parser.add_argument("--gradient-accumulation", type=int, default=int(os.environ.get("GRAD_ACCUM", "1")))
    parser.add_argument("--lr", type=float, default=float(os.environ.get("LR", "2e-5")))
    parser.add_argument("--checkpoint-every", type=int, default=int(os.environ.get("CHECKPOINT_EVERY", "4")))
    parser.add_argument("--checkpoint-timeout", type=float, default=float(os.environ.get("CHECKPOINT_TIMEOUT", "600")))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=os.environ.get("DEVICE", "auto"))
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "1234")))
    return parser.parse_args(argv)


def format_example(tokenizer, prompt: str, response: str) -> str:
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]
    apply_chat_template = getattr(tokenizer, "apply_chat_template", None)
    if apply_chat_template is not None:
        try:
            return apply_chat_template(messages, tokenize=False)
        except Exception:
            pass
    return f"User: {prompt}\nAssistant: {response}"


def load_examples(path: str | None) -> list[dict[str, str]]:
    if path is None:
        return list(SYNTHETIC_EXAMPLES)
    rows: list[dict[str, str]] = []
    with Path(path).open() as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            prompt = item.get("prompt") or item.get("question") or item.get("input")
            response = item.get("response") or item.get("answer") or item.get("output")
            if prompt is None or response is None:
                raise ValueError(f"JSONL row must include prompt/response-like fields: {item}")
            rows.append({"prompt": str(prompt), "response": str(response)})
    if not rows:
        raise ValueError(f"no examples loaded from {path}")
    return rows


def post_json(url: str | None, path: str, payload: dict) -> dict | None:
    if not url:
        return None
    data = json.dumps(payload).encode()
    req = request.Request(
        f"{url.rstrip('/')}{path}",
        data=data,
        headers={"content-type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=2) as response:
            return json.loads(response.read().decode())
    except Exception:
        return None


def maybe_init_dist(device_type: str) -> None:
    import torch.distributed as dist

    if int(os.environ.get("WORLD_SIZE", "1")) <= 1:
        return
    if dist.is_available() and not dist.is_initialized():
        backend = "nccl" if device_type == "cuda" else "gloo"
        dist.init_process_group(backend)


def maybe_destroy_dist() -> None:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def unwrap_model(model):
    return getattr(model, "module", model)


def wait_for_checkpoint(sess, record, timeout_s: float) -> str:
    deadline = time.time() + timeout_s
    manager = getattr(sess, "_checkpoint_manager", None)
    if manager is None:
        return "unknown"
    status = "unknown"
    while time.time() < deadline:
        registry = manager.poll()
        for item in registry.records:
            if item.id == record.id:
                status = str(getattr(item.status, "value", item.status))
                if status in {"committed", "failed"}:
                    return status
        time.sleep(0.5)
    return status


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    use_cuda = args.device == "cuda" or (
        args.device == "auto"
        and os.environ.get("FLUID_DISABLE_CUDA") != "1"
        and torch.cuda.is_available()
    )
    if use_cuda:
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")
    maybe_init_dist(device.type)

    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    coord = os.environ.get("FLUID_COORDINATOR_URL")
    job_id = os.environ.get("FLUID_JOB_ID", f"qwen-1-5b-{os.getpid()}")
    post_json(coord, "/v1/jobs/register", {"job_id": job_id})
    post_json(coord, f"/v1/ranks/{rank}/heartbeat", {"job_id": job_id, "world_size": world})

    torch.manual_seed(args.seed + rank)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
    )
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.to(device)
    model.train()

    dataset = TokenizedTextDataset(tokenizer, load_examples(args.data_jsonl), args.max_len)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    policy = fluid.RecoveryPolicy.from_yaml(args.policy) if args.policy else fluid.RecoveryPolicy()
    losses: list[float] = []
    checkpoint_statuses: list[dict[str, str]] = []

    try:
        with fluid.session(policy=policy, backend="pytorch", job_name=job_id) as sess:
            mesh = fluid.MeshSpec("train").axes(dp=fluid.Axis(world, min_size=1))
            sess.register_mesh(mesh)
            sess.realize(fluid.DataParallel(axis="dp"))
            model, optimizer, _scheduler, loader = sess.prepare_ddp(
                model=model,
                optimizer=optimizer,
                dataset=dataset,
                batch_size=args.batch_size,
            )
            batches = iter(loader)
            optimizer.zero_grad(set_to_none=True)
            for step in range(args.steps):
                with sess.boundary("train_step", rank=rank, step=step):
                    running_loss = 0.0
                    for micro_step in range(args.gradient_accumulation):
                        try:
                            batch = next(batches)
                        except StopIteration:
                            batches = iter(loader)
                            batch = next(batches)
                        batch = {key: value.to(device) for key, value in batch.items()}
                        out = model(**batch)
                        loss = out.loss / args.gradient_accumulation
                        loss.backward()
                        running_loss += float(loss.detach().cpu()) * args.gradient_accumulation
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                losses.append(running_loss)
                post_json(coord, f"/v1/ranks/{rank}/heartbeat", {"job_id": job_id, "step": step, "loss": running_loss})

                if rank == 0 and args.checkpoint_every > 0 and (step + 1) % args.checkpoint_every == 0:
                    record = sess.checkpoint_async(checkpoint_dir)
                    status = wait_for_checkpoint(sess, record, args.checkpoint_timeout)
                    checkpoint_statuses.append({"id": record.id, "path": record.path, "status": status})
                    post_json(coord, f"/v1/jobs/{job_id}/checkpoints", {"checkpoint_id": record.id, "path": record.path, "step": step + 1})
                    if status == "committed":
                        post_json(coord, f"/v1/jobs/{job_id}/checkpoints/{record.id}/commit", {})
                    else:
                        raise RuntimeError(f"checkpoint {record.id} did not commit before timeout: {status}")

            if rank == 0:
                unwrap_model(model).save_pretrained(output_dir / "final_model")
                tokenizer.save_pretrained(output_dir / "final_model")
                summary = {
                    "job_id": job_id,
                    "model": args.model,
                    "world_size": world,
                    "steps": args.steps,
                    "batch_size": args.batch_size,
                    "max_len": args.max_len,
                    "losses": losses,
                    "checkpoints": checkpoint_statuses,
                }
                (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
                print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    finally:
        maybe_destroy_dist()


if __name__ == "__main__":
    main()
