"""Quick 2-axis smoke test: DP=2 x TP=4 on 8 GPUs, two steps."""
from __future__ import annotations

import datetime
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    SEED, build_2d_mesh, build_model_and_loader, cuda_set_device,
    dp_allreduce_grads,
)


def main() -> None:
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = cuda_set_device(local_rank)
    torch.manual_seed(SEED)
    dist.init_process_group(backend="nccl",
                             timeout=datetime.timedelta(seconds=120))

    mesh = build_2d_mesh(device=device, world=world, rank=rank)
    if rank == 0:
        print(f"[mesh] dp={mesh.dp_size} tp={mesh.tp_size}")
    model, optimizer, loader, _ = build_model_and_loader(
        device=device, rank=rank, world=world, mesh_info=mesh,
    )

    if rank == 0:
        # HF's TP path stores plain nn.Parameter with local-shard storage and
        # uses module-level hooks for collectives. So we verify TP by looking
        # at named parameter sizes against the un-sharded reference.
        cfg = model.config
        n_attn = cfg.num_attention_heads
        n_kv = cfg.num_key_value_heads
        hidden = cfg.hidden_size
        head_dim = hidden // n_attn
        for name, p in model.named_parameters():
            if "layers.0.self_attn" in name:
                expected_full = {
                    "q_proj.weight": (hidden, hidden),
                    "k_proj.weight": (n_kv * head_dim, hidden),
                    "v_proj.weight": (n_kv * head_dim, hidden),
                    "o_proj.weight": (hidden, hidden),
                }
                key = name.rsplit("self_attn.", 1)[-1]
                if key in expected_full:
                    print(f"[shard] {key}: full={expected_full[key]} "
                          f"local={tuple(p.shape)}")
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[shard] local param count: {n_params/1e9:.2f}B "
              f"(full Qwen2.5-7B = ~7.6B, expect ~{7.6/mesh.tp_size:.2f}B with TP={mesh.tp_size})")

    batches = iter(loader)
    for step in range(2):
        batch = next(batches)
        batch = {k: v.to(device) for k, v in batch.items()}
        t = time.time()
        optimizer.zero_grad(set_to_none=True)
        out = model(**batch)
        loss = out.loss
        loss.backward()
        dp_allreduce_grads(model, mesh.dp_group)
        optimizer.step()
        torch.cuda.synchronize()
        if rank == 0:
            mem = torch.cuda.max_memory_allocated() / 1e9
            print(f"[step {step}] loss={float(loss):.4f} "
                  f"wall={time.time()-t:.2f}s peak_mem={mem:.1f}GB")

    dist.destroy_process_group()
    if rank == 0:
        print("[smoke] OK")


if __name__ == "__main__":
    main()
