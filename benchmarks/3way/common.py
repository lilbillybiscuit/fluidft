"""Shared utilities for the fluidft / torchft / nvrx 3-way comparison.

The workload is real: Qwen 7B fine-tuning on GSM8K with two axes of
parallelism — Data Parallel and Tensor Parallel. The default 8-GPU layout is
DP=2 x TP=4 (override via env DP_SIZE / TP_SIZE). Each framework gets
identical model, mesh, optimizer, dataset, and per-step compute; only the
fault-tolerance plumbing differs.
"""

from __future__ import annotations

import json
import os
import socket
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist

SEED = 1234
DEFAULT_MODEL = os.environ.get("BENCH_MODEL", "Qwen/Qwen2.5-7B-Instruct")
DEFAULT_GSM8K = os.environ.get(
    "BENCH_GSM8K_PATH",
    "/home/bq/projects/csproj/rltest/data/gsm8k/train.parquet",
)
DEFAULT_MAX_LEN = 128


class GSM8KDataset(torch.utils.data.Dataset):
    """Tokenized GSM8K parquet -> input_ids/attention_mask/labels."""

    def __init__(self, tokenizer, examples: list[dict], max_len: int = DEFAULT_MAX_LEN) -> None:
        self.rows = []
        for item in examples:
            text = _format_example(tokenizer, item["prompt"], item["response"])
            enc = tokenizer(text, max_length=max_len, padding="max_length",
                            truncation=True, return_tensors="pt")
            labels = enc["input_ids"].clone()
            labels[enc["attention_mask"] == 0] = -100
            self.rows.append({
                "input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "labels": labels.squeeze(0),
            })

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        return self.rows[idx]


def _format_example(tokenizer, prompt: str, response: str) -> str:
    messages = [{"role": "user", "content": prompt},
                {"role": "assistant", "content": response}]
    apply = getattr(tokenizer, "apply_chat_template", None)
    if apply is not None:
        try:
            return apply(messages, tokenize=False)
        except Exception:
            pass
    return f"User: {prompt}\nAssistant: {response}"


def load_gsm8k_examples(path: str = DEFAULT_GSM8K, *, limit: int = 256) -> list[dict]:
    import pandas as pd
    df = pd.read_parquet(path).head(limit)
    out: list[dict] = []
    for item in df.to_dict(orient="records"):
        prompt = item.get("prompt") or item.get("question") or item.get("input")
        if isinstance(prompt, list) and prompt:
            first = prompt[-1]
            prompt = first.get("content", "") if isinstance(first, dict) else str(first)
        response = None
        rm = item.get("reward_model")
        if isinstance(rm, dict):
            response = rm.get("ground_truth")
        if response is None:
            for k in ("response", "answer", "output", "ground_truth"):
                if item.get(k) is not None:
                    response = str(item[k])
                    break
        if prompt is None or response is None:
            continue
        out.append({"prompt": str(prompt), "response": str(response)})
    return out


@dataclass
class MeshInfo:
    """Coordinates of this rank inside the 2-D (dp, tp) mesh."""
    mesh: object
    dp_size: int
    tp_size: int
    dp_rank: int
    tp_rank: int
    dp_group: object | None
    tp_group: object | None


def parse_mesh_shape(world: int) -> tuple[int, int]:
    """Read DP_SIZE / TP_SIZE from env; fall back to (world, 1)."""
    dp = int(os.environ.get("DP_SIZE", "0"))
    tp = int(os.environ.get("TP_SIZE", "0"))
    if dp <= 0 and tp <= 0:
        return world, 1
    if dp <= 0:
        dp = world // max(tp, 1)
    if tp <= 0:
        tp = world // max(dp, 1)
    if dp * tp != world:
        raise ValueError(f"DP_SIZE={dp} * TP_SIZE={tp} must equal world={world}")
    return dp, tp


def build_2d_mesh(*, device: str, world: int, rank: int) -> MeshInfo:
    """Construct a 2-D (dp, tp) device mesh and return per-rank coordinates.

    Layout: rank = dp_rank * tp_size + tp_rank (row-major over tp).
    """
    from torch.distributed.device_mesh import init_device_mesh

    dp_size, tp_size = parse_mesh_shape(world)
    device_type = "cuda" if device.startswith("cuda") else "cpu"
    if dp_size == 1 or tp_size == 1:
        # Still build a 2-D mesh so HF's tp_plan path is exercised uniformly.
        mesh = init_device_mesh(device_type, (dp_size, tp_size),
                                mesh_dim_names=("dp", "tp"))
    else:
        mesh = init_device_mesh(device_type, (dp_size, tp_size),
                                mesh_dim_names=("dp", "tp"))
    dp_rank = rank // tp_size
    tp_rank = rank % tp_size
    dp_group = mesh["dp"].get_group() if dp_size > 1 else None
    tp_group = mesh["tp"].get_group() if tp_size > 1 else None
    return MeshInfo(mesh=mesh, dp_size=dp_size, tp_size=tp_size,
                    dp_rank=dp_rank, tp_rank=tp_rank,
                    dp_group=dp_group, tp_group=tp_group)


def build_model_and_loader(*, device: str, rank: int, world: int,
                            mesh_info: MeshInfo | None = None, batch: int = 1,
                            max_len: int = DEFAULT_MAX_LEN,
                            model_name: str = DEFAULT_MODEL):
    """Load Qwen + tokenizer + GSM8K and return (model, optim, loader, tokenizer).

    If ``mesh_info.tp_size > 1``, the model is loaded with HF's auto tensor-
    parallel plan along the ``tp`` mesh dim; gradients are DP-replicated by
    ``dp_allreduce_grads`` after each ``backward()``. The data sampler shards
    across the DP dim only, so all ranks within a TP group see the same batch.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch.optim as optim

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    examples = load_gsm8k_examples()
    dataset = GSM8KDataset(tokenizer, examples, max_len=max_len)

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    tp_size = mesh_info.tp_size if mesh_info is not None else 1
    if tp_size > 1 and mesh_info is not None:
        # Apply HF's predefined Qwen2 tp_plan along the tp axis of the 2-D mesh.
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype,
            tp_plan="auto", device_mesh=mesh_info.mesh, tp_size=tp_size,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        model.to(device)
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.train()

    optimizer = optim.AdamW(model.parameters(), lr=2e-5, foreach=False)

    if mesh_info is not None and mesh_info.dp_size > 1:
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, num_replicas=mesh_info.dp_size, rank=mesh_info.dp_rank,
            shuffle=False, seed=SEED,
        )
    elif world > 1:
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, num_replicas=world, rank=rank, shuffle=False, seed=SEED,
        )
    else:
        sampler = None
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch, sampler=sampler,
                                          shuffle=False)
    return model, optimizer, loader, tokenizer


def dp_allreduce_grads(model, dp_group) -> None:
    """All-reduce-mean gradients across the DP group.

    Works whether parameters are plain tensors or DTensors: for DTensor we
    operate on the local shard view, which all DP-peer ranks at the same TP
    coordinate hold identically-shaped.
    """
    if dp_group is None:
        return
    from torch.distributed.tensor import DTensor
    world_dp = dist.get_world_size(group=dp_group)
    if world_dp <= 1:
        return
    inv = 1.0 / world_dp
    for p in model.parameters():
        if p.grad is None:
            continue
        g = p.grad
        local = g.to_local() if isinstance(g, DTensor) else g
        dist.all_reduce(local, op=dist.ReduceOp.SUM, group=dp_group)
        local.mul_(inv)


def append_event(path: Path, event: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as h:
        h.write(json.dumps({"ts": time.time(), **event}) + "\n")


def host() -> str:
    return socket.gethostname()


def cuda_set_device(local_rank: int) -> str:
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        return f"cuda:{local_rank}"
    return "cpu"


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@dataclass
class RunResult:
    framework: str
    started_steps: int = 0
    completed_steps: int = 0
    target_steps: int = 0
    pre_fault_step: int | None = None
    post_fault_step: int | None = None
    recovery_latency_s: float | None = None
    retained_capacity: float | None = None
    initial_loss: float | None = None
    final_loss: float | None = None
    losses: list[float] = field(default_factory=list)
    wall_s: float = 0.0
    survived_kill: bool = False
    error: str | None = None
    killed_rank: int | None = None
    killed_at_wall_s: float | None = None
    extra: dict = field(default_factory=dict)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))
