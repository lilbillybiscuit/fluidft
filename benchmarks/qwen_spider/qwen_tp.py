"""Apply tensor parallelism to a Qwen2 / Qwen2.5 model using PyTorch's
``parallelize_module`` API. Operates on the on-disk HF ``Qwen2ForCausalLM``
shape; intercepts q/k/v/o linear projections and the gated MLP (gate, up, down).
Returns the same model object with parameters converted to DTensors sharded
along the TP axis of the supplied DeviceMesh.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    PrepareModuleInput,
    RowwiseParallel,
    SequenceParallel,
    parallelize_module,
)


def apply_tp_to_qwen(model, tp_mesh: DeviceMesh) -> None:
    """In-place TP for a Qwen2 / Qwen2.5 ForCausalLM.

    Sharding plan (vanilla 1D TP, no sequence parallel for simplicity):
      - embed_tokens: replicated (small enough; vocab not sharded)
      - per layer:
          self_attn.{q_proj,k_proj,v_proj}: Colwise -> outputs shard hidden
          self_attn.o_proj: Rowwise -> sums across TP into replicated
          mlp.{gate_proj,up_proj}: Colwise
          mlp.down_proj: Rowwise
      - lm_head: Colwise (vocab sharded across TP), with replicated input
    """
    if tp_mesh.size() == 1:
        return  # nothing to do

    base = _unwrap_base(model)
    n_layers = len(base.layers)

    for i in range(n_layers):
        layer = base.layers[i]
        plan = {
            "self_attn.q_proj": ColwiseParallel(),
            "self_attn.k_proj": ColwiseParallel(),
            "self_attn.v_proj": ColwiseParallel(),
            "self_attn.o_proj": RowwiseParallel(),
            "mlp.gate_proj": ColwiseParallel(),
            "mlp.up_proj": ColwiseParallel(),
            "mlp.down_proj": RowwiseParallel(),
        }
        parallelize_module(layer, tp_mesh, plan)
        attn = layer.self_attn
        if hasattr(attn, "num_heads"):
            attn.num_heads = attn.num_heads // tp_mesh.size()
        if hasattr(attn, "num_key_value_heads"):
            attn.num_key_value_heads = max(
                1, attn.num_key_value_heads // tp_mesh.size()
            )
        if hasattr(attn, "hidden_size"):
            attn.hidden_size = attn.hidden_size // tp_mesh.size()

    parallelize_module(
        model,
        tp_mesh,
        {"lm_head": ColwiseParallel(output_layouts=Replicate())},
    )


def _unwrap_base(model):
    if hasattr(model, "model"):
        m = model.model
        if hasattr(m, "layers"):
            return m
        if hasattr(m, "model") and hasattr(m.model, "layers"):
            return m.model
    if hasattr(model, "layers"):
        return model
    raise AttributeError("could not find decoder.layers on the supplied model")


def apply_tp_to_qwen_stage(stage_module, tp_mesh: DeviceMesh) -> None:
    """Apply the same per-layer TP plan to a Qwen pipeline stage.

    Stage modules expose a ``layers`` ModuleList (the contiguous slice this
    PP rank owns) and may also expose ``lm_head`` (only on the last stage).
    The embedding on stage 0 is kept replicated.
    """
    if tp_mesh.size() == 1:
        return
    for layer in stage_module.layers:
        plan = {
            "self_attn.q_proj": ColwiseParallel(),
            "self_attn.k_proj": ColwiseParallel(),
            "self_attn.v_proj": ColwiseParallel(),
            "self_attn.o_proj": RowwiseParallel(),
            "mlp.gate_proj": ColwiseParallel(),
            "mlp.up_proj": ColwiseParallel(),
            "mlp.down_proj": RowwiseParallel(),
        }
        parallelize_module(layer, tp_mesh, plan)
        attn = layer.self_attn
        if hasattr(attn, "num_heads"):
            attn.num_heads = attn.num_heads // tp_mesh.size()
        if hasattr(attn, "num_key_value_heads"):
            attn.num_key_value_heads = max(1, attn.num_key_value_heads // tp_mesh.size())
        if hasattr(attn, "hidden_size"):
            attn.hidden_size = attn.hidden_size // tp_mesh.size()
    if getattr(stage_module, "lm_head", None) is not None:
        parallelize_module(
            stage_module, tp_mesh,
            {"lm_head": ColwiseParallel(output_layouts=Replicate())},
        )


def per_rank_parameter_bytes(model) -> int:
    """Sum the local-shard byte size of every parameter (DTensor or regular)."""
    total = 0
    for p in model.parameters():
        local = p.to_local() if hasattr(p, "to_local") else p
        total += local.numel() * local.element_size()
    return total
