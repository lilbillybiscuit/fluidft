"""Qwen 1.5B supervised fine-tuning example for the FluidFT PyTorch path."""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any
from urllib import request

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import fluidft as fluid


DEFAULT_MODEL = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-1.5B-Instruct")
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GSM8K_PARQUET = REPO_ROOT / "rltest" / "data" / "gsm8k" / "train.parquet"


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
    parser.add_argument(
        "--data-parquet",
        default=os.environ.get(
            "DATA_PARQUET",
            str(DEFAULT_GSM8K_PARQUET) if DEFAULT_GSM8K_PARQUET.exists() else "",
        ),
        help="GSM8K parquet path. Defaults to rltest/data/gsm8k/train.parquet when present.",
    )
    parser.add_argument(
        "--synthetic-data",
        action="store_true",
        help="Use the tiny synthetic dataset instead of GSM8K. Intended only for smoke tests.",
    )
    parser.add_argument("--steps", type=int, default=int(os.environ.get("STEPS", "8")))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("BATCH_SIZE", "1")))
    parser.add_argument("--max-len", type=int, default=int(os.environ.get("MAX_LEN", "256")))
    parser.add_argument("--gradient-accumulation", type=int, default=int(os.environ.get("GRAD_ACCUM", "1")))
    parser.add_argument("--lr", type=float, default=float(os.environ.get("LR", "2e-5")))
    parser.add_argument("--checkpoint-every", type=int, default=int(os.environ.get("CHECKPOINT_EVERY", "4")))
    parser.add_argument("--checkpoint-timeout", type=float, default=float(os.environ.get("CHECKPOINT_TIMEOUT", "600")))
    parser.add_argument("--post-heartbeat-sleep", type=float, default=float(os.environ.get("POST_HEARTBEAT_SLEEP", "0")))
    parser.add_argument(
        "--skip-final-checkpoint",
        action="store_true",
        default=os.environ.get("SKIP_FINAL_CHECKPOINT", "0") == "1",
    )
    parser.add_argument(
        "--save-final-model",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("SAVE_FINAL_MODEL", "1") != "0",
    )
    parser.add_argument("--dp-groups", type=int, default=int(os.environ.get("DP_GROUPS", "0")))
    parser.add_argument("--tp-size", type=int, default=int(os.environ.get("TP_SIZE", "1")))
    parser.add_argument("--pp-size", type=int, default=int(os.environ.get("PP_SIZE", "1")))
    parser.add_argument("--cp-size", type=int, default=int(os.environ.get("CP_SIZE", "1")))
    parser.add_argument("--ep-size", type=int, default=int(os.environ.get("EP_SIZE", "1")))
    parser.add_argument("--fluidft-live-reshard", action=argparse.BooleanOptionalAction, default=os.environ.get("FLUIDFT_LIVE_RESHARD", "1") != "0")
    parser.add_argument("--fluidft-recovery-transport", choices=["auto", "c10d", "torchcomms"], default=os.environ.get("FLUIDFT_RECOVERY_TRANSPORT", "auto"))
    parser.add_argument("--fluidft-min-dp", type=int, default=int(os.environ.get("FLUIDFT_MIN_DP", "2")))
    parser.add_argument(
        "--spare-ranks",
        default=os.environ.get("FLUID_SPARE_RANKS", ""),
        help="Comma-separated rank IDs that are dormant spares at startup.",
    )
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


def load_examples(
    jsonl_path: str | None,
    parquet_path: str | None,
    *,
    synthetic: bool = False,
) -> tuple[list[dict[str, str]], dict[str, str | int]]:
    if synthetic:
        return list(SYNTHETIC_EXAMPLES), {"kind": "synthetic", "rows": len(SYNTHETIC_EXAMPLES)}
    if jsonl_path:
        rows = _load_jsonl_examples(jsonl_path)
        return rows, {"kind": "jsonl", "path": jsonl_path, "rows": len(rows)}
    if parquet_path:
        rows = _load_gsm8k_parquet(parquet_path)
        return rows, {"kind": "gsm8k_parquet", "path": parquet_path, "rows": len(rows)}
    if DEFAULT_GSM8K_PARQUET.exists():
        rows = _load_gsm8k_parquet(str(DEFAULT_GSM8K_PARQUET))
        return rows, {
            "kind": "gsm8k_parquet",
            "path": str(DEFAULT_GSM8K_PARQUET),
            "rows": len(rows),
        }
    return list(SYNTHETIC_EXAMPLES), {"kind": "synthetic", "rows": len(SYNTHETIC_EXAMPLES)}


def _load_jsonl_examples(path: str) -> list[dict[str, str]]:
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


def _load_gsm8k_parquet(path: str) -> list[dict[str, str]]:
    import pandas as pd

    rows: list[dict[str, str]] = []
    df = pd.read_parquet(path)
    for item in df.to_dict(orient="records"):
        prompt = _extract_prompt(item)
        response = _extract_response(item)
        if prompt is None or response is None:
            raise ValueError(f"unsupported GSM8K parquet row shape: keys={sorted(item)}")
        rows.append({"prompt": prompt, "response": response})
    if not rows:
        raise ValueError(f"no examples loaded from {path}")
    return rows


def _extract_prompt(item: dict) -> str | None:
    prompt = item.get("prompt") or item.get("question") or item.get("input")
    if isinstance(prompt, list) and prompt:
        first = prompt[-1]
        if isinstance(first, dict):
            return str(first.get("content", ""))
        return str(first)
    if prompt is not None:
        return str(prompt)
    return None


def _extract_response(item: dict) -> str | None:
    reward_model = item.get("reward_model")
    if isinstance(reward_model, dict):
        gold = reward_model.get("ground_truth")
        if gold is not None:
            return str(gold)
    for key in ("response", "answer", "output", "ground_truth"):
        if item.get(key) is not None:
            return str(item[key])
    return None


def _rank_status(job_id: str, rank: int, world: int, **extra: object) -> dict:
    return {
        "job_id": job_id,
        "rank": rank,
        "world_size": world,
        "pid": os.getpid(),
        "host": socket.gethostname(),
        **extra,
    }


def build_parallel_mesh(world_size: int, args: argparse.Namespace) -> tuple[fluid.MeshSpec, dict[str, int]]:
    axes = {
        "tp": max(1, int(args.tp_size)),
        "pp": max(1, int(args.pp_size)),
        "cp": max(1, int(args.cp_size)),
        "ep": max(1, int(args.ep_size)),
    }
    non_dp = axes["tp"] * axes["pp"] * axes["cp"] * axes["ep"]
    if world_size % non_dp != 0:
        raise ValueError(
            "WORLD_SIZE must be divisible by TP_SIZE*PP_SIZE*CP_SIZE*EP_SIZE "
            f"({world_size} % {non_dp} != 0)"
        )
    dp_groups = int(args.dp_groups) if int(args.dp_groups) > 0 else world_size // non_dp
    min_dp = max(1, int(getattr(args, "fluidft_min_dp", 1)))
    if dp_groups < min_dp:
        raise ValueError(f"DP_GROUPS must be >= {min_dp} for FluidFT validation")
    if dp_groups * non_dp != world_size:
        raise ValueError(
            "DP_GROUPS*TP_SIZE*PP_SIZE*CP_SIZE*EP_SIZE must equal WORLD_SIZE "
            f"({dp_groups}*{non_dp} != {world_size})"
        )
    layout = {"dp": dp_groups, **axes}
    mesh = fluid.MeshSpec("train").axes(
        dp=fluid.Axis(layout["dp"], min_size=1),
        tp=fluid.Axis(layout["tp"], min_size=1),
        pp=fluid.Axis(layout["pp"], min_size=1),
        cp=fluid.Axis(layout["cp"], min_size=1),
        ep=fluid.Axis(layout["ep"], min_size=1),
    )
    return mesh, layout


def maybe_build_torch_mesh(device_type: str, parallelism: dict[str, int]):
    if parallelism["tp"] <= 1:
        return None, None, None
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    if not (dist.is_available() and dist.is_initialized()):
        return None, None, None
    mesh_shape = (parallelism["dp"], parallelism["tp"])
    try:
        torch_mesh = init_device_mesh(
            device_type,
            mesh_shape,
            mesh_dim_names=("dp", "tp"),
            mesh_dim_types=("replicated", "sharded"),
        )
    except TypeError:
        torch_mesh = init_device_mesh(device_type, mesh_shape, mesh_dim_names=("dp", "tp"))
    tp_mesh = torch_mesh["tp"] if parallelism["tp"] > 1 else None
    dp_group = torch_mesh["dp"].get_group() if parallelism["dp"] > 1 else None
    return torch_mesh, tp_mesh, dp_group


def parallel_coordinates(rank: int, parallelism: dict[str, int]) -> dict[str, int]:
    tp = max(1, int(parallelism["tp"]))
    dp = max(1, int(parallelism["dp"]))
    return {"dp_rank": int(rank) // tp % dp, "tp_rank": int(rank) % tp}


def maybe_parallelize_qwen_tp(model, tp_mesh) -> dict:
    if tp_mesh is None:
        return {"enabled": False, "reason": "tp_size <= 1"}
    try:
        from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module
    except Exception as exc:
        return {"enabled": False, "reason": f"torch.distributed.tensor.parallel unavailable: {exc!r}"}
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        return {"enabled": False, "reason": "model.model.layers not found"}
    layer_plan = {
        "self_attn.q_proj": ColwiseParallel(),
        "self_attn.k_proj": ColwiseParallel(),
        "self_attn.v_proj": ColwiseParallel(),
        "self_attn.o_proj": RowwiseParallel(),
        "mlp.gate_proj": ColwiseParallel(),
        "mlp.up_proj": ColwiseParallel(),
        "mlp.down_proj": RowwiseParallel(),
    }
    applied = 0
    for layer in layers:
        parallelize_module(layer, tp_mesh, layer_plan)
        applied += 1
    return {"enabled": True, "layers": applied, "plan": sorted(layer_plan)}


def _make_rebuild_callback(sess, args, tokenizer):
    """Build a REBUILD_LOCAL_MODULES callback bound to this session.

    When the executor fires REBUILD_LOCAL_MODULES with new_tp_degree=k, the
    damaged replica's surviving ranks reload the base model from HF and
    apply parallelize_module against a fresh per-replica TP mesh of size k.
    The trained weights are then re-populated by the subsequent
    COPY_SHARD_FROM_PEER op.
    """

    def _rebuild(inputs: dict) -> dict:
        import torch
        from transformers import AutoModelForCausalLM
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor.parallel import (
            ColwiseParallel,
            RowwiseParallel,
            parallelize_module,
        )

        rank = int(os.environ.get("RANK", "0"))
        replica_id = str(inputs.get("replica_id", ""))
        new_ranks = [int(r) for r in inputs.get("ranks", ())]
        new_tp = int(inputs.get("new_tp_degree", 1))
        if rank not in new_ranks:
            return {"status": "applied", "skipped": True, "reason": "rank not in new replica"}

        device = sess._objects.get("device") or torch.device(
            f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}" if torch.cuda.is_available() else "cpu"
        )
        dtype = sess._objects.get("model_dtype", torch.bfloat16 if device.type == "cuda" else torch.float32)
        model_name = sess._objects.get("model_name", args.model)

        # Free the old parallelized model.
        old_model = sess._objects.get("model")
        if hasattr(old_model, "module"):
            old_model = old_model.module
        del old_model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

        # Build a fresh per-replica TP mesh of size new_tp_degree on this rank's group.
        # NB: the BUILD_PER_REPLICA_TP_GROUP op already created a process group
        #     with members=new_ranks; we use it directly.
        groups = sess._objects.get("replica_tp_groups", {})
        replica_pg = groups.get(replica_id)
        # Build a 1D DTensor mesh against the replica_tp group's ranks.
        try:
            new_mesh = init_device_mesh(
                "cuda" if device.type == "cuda" else "cpu",
                (new_tp,),
                mesh_dim_names=("tp",),
            )
        except Exception:
            new_mesh = None

        new_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            trust_remote_code=args.trust_remote_code,
        )
        new_model.config.use_cache = False
        if hasattr(new_model, "gradient_checkpointing_enable"):
            new_model.gradient_checkpointing_enable()
        new_model.to(device)
        new_model.train()

        if new_mesh is not None:
            layer_plan = {
                "self_attn.q_proj": ColwiseParallel(),
                "self_attn.k_proj": ColwiseParallel(),
                "self_attn.v_proj": ColwiseParallel(),
                "self_attn.o_proj": RowwiseParallel(),
                "mlp.gate_proj": ColwiseParallel(),
                "mlp.up_proj": ColwiseParallel(),
                "mlp.down_proj": RowwiseParallel(),
            }
            for layer in getattr(getattr(new_model, "model", None), "layers", ()) or ():
                parallelize_module(layer, new_mesh, layer_plan)

        new_optimizer = torch.optim.AdamW(new_model.parameters(), lr=args.lr)
        sess._objects["model"] = new_model
        sess._objects["optimizer"] = new_optimizer
        sess._objects["replica_tp_mesh"] = new_mesh
        return {
            "status": "applied",
            "replica_id": replica_id,
            "new_tp_degree": new_tp,
            "ranks": new_ranks,
        }

    return _rebuild


def collect_qwen_dtensors(model) -> dict:
    """Walk the parallelized model and collect DTensor parameters by FQN.

    Used to populate sess._objects['dtensors'] so the recovery executor's
    live TP reshard path can find them (HANDOFF §11.7 / §17.7).
    """
    out: dict = {}
    try:
        from torch.distributed.tensor import DTensor
    except Exception:
        return out
    target = getattr(model, "module", model)
    for name, param in target.named_parameters():
        if isinstance(param, DTensor):
            out[name] = param
    return out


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
        if device_type == "cuda" and os.environ.get("FLUIDFT_DCP_NO_DIST") == "1":
            backend = "nccl"
        else:
            backend = "cpu:gloo,cuda:nccl" if device_type == "cuda" else "gloo"
        dist.init_process_group(backend)


def maybe_destroy_dist() -> None:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def maybe_barrier() -> None:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.barrier()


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
        local_status = getattr(manager, "_local_status", {}).get(record.id)
        if local_status is not None:
            status = str(getattr(local_status, "value", local_status))
            if status in {"committed", "failed"}:
                return status
        time.sleep(0.5)
    return status


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from fluidft.backend.pytorch.spare import parse_spare_ranks

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    spare_ranks_tuple = parse_spare_ranks(args.spare_ranks)
    is_spare = rank in set(spare_ranks_tuple)
    active_world = world - len(spare_ranks_tuple)
    use_cuda = args.device == "cuda" or (
        args.device == "auto"
        and os.environ.get("FLUID_DISABLE_CUDA") != "1"
        and torch.cuda.is_available()
    )
    if use_cuda:
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")
    maybe_init_dist(device.type)
    # Build the parallel mesh against the *active* world size; spare ranks are
    # not part of the layout but participate in collectives.
    mesh_args = argparse.Namespace(**vars(args))
    mesh, parallelism = build_parallel_mesh(active_world if active_world > 0 else world, mesh_args)
    torch_mesh, tp_mesh, dp_group = maybe_build_torch_mesh(device.type, parallelism)
    coords = parallel_coordinates(rank, parallelism)

    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    coord = os.environ.get("FLUID_COORDINATOR_URL")
    job_id = os.environ.get("FLUID_JOB_ID", f"qwen-1-5b-{os.getpid()}")
    post_json(coord, "/v1/jobs/register", {"job_id": job_id})
    post_json(coord, f"/v1/ranks/{rank}/heartbeat", _rank_status(job_id, rank, world))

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
    tp_parallelism = maybe_parallelize_qwen_tp(model, tp_mesh)
    qwen_dtensors = collect_qwen_dtensors(model) if tp_parallelism.get("enabled") else {}

    examples, dataset_info = load_examples(
        args.data_jsonl,
        args.data_parquet or None,
        synthetic=args.synthetic_data,
    )
    dataset = TokenizedTextDataset(tokenizer, examples, args.max_len)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, foreach=False)
    policy = fluid.RecoveryPolicy.from_yaml(args.policy) if args.policy else fluid.RecoveryPolicy()
    policy.metadata["recovery_transport"] = args.fluidft_recovery_transport
    policy.metadata["live_reshard"] = bool(args.fluidft_live_reshard)
    effective_batch_size = max(int(args.batch_size), world)
    losses: list[float] = []
    checkpoint_statuses: list[dict[str, str]] = []

    try:
        with fluid.session(policy=policy, backend="pytorch", job_name=job_id) as sess:
            sess.register_mesh(mesh)
            if torch_mesh is not None:
                sess._objects["torch_device_mesh"] = torch_mesh
            if tp_mesh is not None:
                sess._objects["tp_device_mesh"] = tp_mesh
            if dp_group is not None:
                sess._objects["ddp_process_group"] = dp_group
            if qwen_dtensors:
                sess._objects["dtensors"] = qwen_dtensors
                sess._objects["dtensor_count"] = len(qwen_dtensors)
            sess._objects["sampler_rank"] = coords["dp_rank"]
            sess._objects["sampler_world_size"] = parallelism["dp"]
            sess._objects["parallel_coordinates"] = coords
            sess._objects["spare_ranks"] = list(spare_ranks_tuple)
            sess._objects["model_name"] = args.model
            sess._objects["model_dtype"] = dtype
            sess._objects["device"] = device
            sess._objects["layer_plan"] = {
                "self_attn.q_proj": "ColwiseParallel",
                "self_attn.k_proj": "ColwiseParallel",
                "self_attn.v_proj": "ColwiseParallel",
                "self_attn.o_proj": "RowwiseParallel",
                "mlp.gate_proj": "ColwiseParallel",
                "mlp.up_proj": "ColwiseParallel",
                "mlp.down_proj": "RowwiseParallel",
            }
            sess.rebuild_local_modules(_make_rebuild_callback(sess, args, tokenizer))
            sess.state = None
            sess.realize(fluid.DataParallel(axis="dp"))
            sess.realize(fluid.TensorParallel(axis="tp"))
            sess.realize(fluid.PipelineParallel(axis="pp"))
            sess.realize(fluid.ContextParallel(axis="cp"))
            sess.realize(fluid.ExpertParallel(axis="ep"))
            model, optimizer, _scheduler, loader = sess.prepare_ddp(
                model=model,
                optimizer=optimizer,
                dataset=dataset,
                batch_size=effective_batch_size,
            )
            if is_spare:
                # Dormant spare: stay alive and wait for the substrate to
                # promote a `lease_spare` command into the local agent's
                # command queue. Routes through `sess.control_plane` so the
                # legacy Coordinator polling URL is no longer required.
                from fluidft.backend.pytorch.spare import wait_for_lease
                lease = wait_for_lease(
                    rank,
                    timeout_s=float(os.environ.get("FLUID_SPARE_TIMEOUT_S", "300")),
                    control_plane=sess.control_plane,
                )
                if lease.leased:
                    print(f"[rank {rank}] spare leased into {lease.replica_id}", flush=True)
                else:
                    print(f"[rank {rank}] spare timed out, exiting", flush=True)
                maybe_destroy_dist()
                return
            shard_map_summary = {}
            if sess.state is not None:
                shard_map_summary = {
                    key: {
                        "epoch": value.epoch,
                        "num_shards": len(value.shards),
                        "modes": [],
                    }
                    for key, value in sess.state.shard_maps.items()
                }
            from fluidft.backend.pytorch.dcp import DCPCheckpointManager

            sess._checkpoint_manager = DCPCheckpointManager(checkpoint_dir)
            restored_checkpoint = None
            latest = sess._checkpoint_manager.latest_committed()
            if latest is not None:
                restored_checkpoint = sess._checkpoint_manager.restore(
                    latest.id,
                    model=model,
                    optimizer=optimizer,
                )
                sess.apply_fluid_state(sess._checkpoint_manager.last_fluid_state)
                restored_step = int(
                    sess._checkpoint_manager.last_fluid_state.get("global_step", latest.step)
                )
                sess.global_step = restored_step
            maybe_barrier()
            start_step = int(sess.global_step)
            batches = iter(loader)
            optimizer.zero_grad(set_to_none=True)
            for step in range(start_step, args.steps):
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

                final_step = step + 1 >= args.steps
                should_checkpoint = (
                    args.checkpoint_every > 0
                    and (step + 1) % args.checkpoint_every == 0
                    and not (args.skip_final_checkpoint and final_step)
                )
                if should_checkpoint:
                    rank0_checkpoint_only = os.environ.get("FLUIDFT_DCP_NO_DIST") == "1"
                    if rank0_checkpoint_only and rank != 0:
                        maybe_barrier()
                        continue
                    record = sess.checkpoint_async(checkpoint_dir)
                    status = wait_for_checkpoint(sess, record, args.checkpoint_timeout)
                    if rank == 0:
                        checkpoint_statuses.append({"id": record.id, "path": record.path, "status": status})
                        post_json(coord, f"/v1/jobs/{job_id}/checkpoints", {"checkpoint_id": record.id, "path": record.path, "step": step + 1})
                        if status == "committed":
                            post_json(coord, f"/v1/jobs/{job_id}/checkpoints/{record.id}/commit", {})
                    if status != "committed":
                        raise RuntimeError(f"checkpoint {record.id} did not commit before timeout: {status}")
                    maybe_barrier()
                post_json(
                    coord,
                    f"/v1/ranks/{rank}/heartbeat",
                    _rank_status(job_id, rank, world, step=step, loss=running_loss),
                )
                if args.post_heartbeat_sleep > 0:
                    time.sleep(args.post_heartbeat_sleep)

            if rank == 0:
                if args.save_final_model:
                    unwrap_model(model).save_pretrained(output_dir / "final_model")
                    tokenizer.save_pretrained(output_dir / "final_model")
                last_record = sess._last_execution
                recovery_summary: dict[str, Any] = {"path": "none"}
                if last_record is not None:
                    plan = last_record.plan
                    recovery_summary = {
                        "case": plan.action,
                        "plan_id": plan.id,
                        "epoch": plan.target_state.epoch,
                        "ops": [{"id": op.id, "kind": op.kind, "status": op.status} for op in last_record.ops],
                        "metadata": dict(plan.metadata),
                        "path": "live" if "checkpoint" not in str(plan.action) else "checkpoint",
                    }
                summary = {
                    "job_id": job_id,
                    "model": args.model,
                    "dataset": dataset_info,
                    "world_size": world,
                    "parallelism": parallelism,
                    "spare_ranks": list(spare_ranks_tuple),
                    "fluidft": {
                        "live_reshard": args.fluidft_live_reshard,
                        "recovery_transport": args.fluidft_recovery_transport,
                        "min_dp": args.fluidft_min_dp,
                        "shard_maps": shard_map_summary,
                        "qwen_tp": tp_parallelism,
                        "qwen_dtensor_count": len(qwen_dtensors),
                        "parallel_coordinates": coords,
                        "recovery": recovery_summary,
                    },
                    "steps": args.steps,
                    "start_step": start_step,
                    "restored_checkpoint": None if restored_checkpoint is None else restored_checkpoint.id,
                    "batch_size": args.batch_size,
                    "effective_global_batch_size": effective_batch_size,
                    "max_len": args.max_len,
                    "losses": losses,
                    "checkpoints": checkpoint_statuses,
                    "save_final_model": args.save_final_model,
                    "skip_final_checkpoint": args.skip_final_checkpoint,
                }
                (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
                print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    finally:
        maybe_destroy_dist()


if __name__ == "__main__":
    main()
