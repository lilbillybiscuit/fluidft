"""Manual stage-split for Qwen2 / Qwen2.5 ForCausalLM.

Splits a HF ``Qwen2ForCausalLM`` into N sequential stage modules so each
rank in a pipeline-parallel group owns a contiguous slice of decoder layers.
Stage 0 owns the embedding; the last stage owns the final RMSNorm + lm_head.

Each stage module takes a ``hidden_states`` tensor as input and returns a
``hidden_states`` tensor as output (or logits, on the last stage). This
matches the I/O contract that ``torch.distributed.pipelining.PipelineStage``
expects for a 1F1B schedule built with a microbatch spec on dim 0.

We deliberately keep the per-layer call site close to vanilla Qwen2 so
attention masks, RoPE, and KV behaviour stay correct. We do NOT support
KV-cache here (training only).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class StageBoundaries:
    n_layers: int
    num_stages: int

    def slice_for(self, stage_index: int) -> tuple[int, int]:
        per = self.n_layers // self.num_stages
        rem = self.n_layers % self.num_stages
        start = stage_index * per + min(stage_index, rem)
        end = start + per + (1 if stage_index < rem else 0)
        return start, end


class _LayerStack(nn.Module):
    """Run a contiguous slice of Qwen2 decoder layers on a hidden-state stream."""

    def __init__(self, layers: nn.ModuleList, *, is_first: bool, is_last: bool,
                 embed_tokens: nn.Module | None, norm: nn.Module | None,
                 lm_head: nn.Module | None, rotary_emb: nn.Module | None,
                 hidden_size: int) -> None:
        super().__init__()
        self.layers = layers
        self.is_first = is_first
        self.is_last = is_last
        self.embed_tokens = embed_tokens
        self.norm = norm
        self.lm_head = lm_head
        self.rotary_emb = rotary_emb
        self.hidden_size = hidden_size

    def forward(self, hidden_or_ids: torch.Tensor) -> torch.Tensor:
        if self.is_first:
            input_ids = hidden_or_ids.long()
            hidden = self.embed_tokens(input_ids)
        else:
            hidden = hidden_or_ids

        bsz, seq, _ = hidden.shape
        device = hidden.device
        position_ids = torch.arange(seq, device=device).unsqueeze(0).expand(bsz, -1)
        # Causal mask is applied via attn_implementation="eager" inside each
        # decoder layer when attention_mask is None.
        if self.rotary_emb is not None:
            position_embeddings = self.rotary_emb(hidden, position_ids)
        else:
            position_embeddings = None

        for layer in self.layers:
            kwargs = {}
            if position_embeddings is not None:
                kwargs["position_embeddings"] = position_embeddings
            kwargs["position_ids"] = position_ids
            out = layer(hidden, **kwargs)
            hidden = out[0] if isinstance(out, tuple) else out

        if self.is_last:
            hidden = self.norm(hidden)
            return self.lm_head(hidden)
        return hidden


def split_qwen_into_stages(model, num_stages: int, stage_index: int) -> _LayerStack:
    """Return the stage module for ``stage_index`` (in [0, num_stages))."""
    base = model.model if hasattr(model, "model") and hasattr(model.model, "layers") else model
    n = len(base.layers)
    bounds = StageBoundaries(n_layers=n, num_stages=num_stages)
    start, end = bounds.slice_for(stage_index)

    is_first = stage_index == 0
    is_last = stage_index == num_stages - 1

    return _LayerStack(
        layers=nn.ModuleList(list(base.layers[start:end])),
        is_first=is_first,
        is_last=is_last,
        embed_tokens=base.embed_tokens if is_first else None,
        norm=base.norm if is_last else None,
        lm_head=model.lm_head if is_last else None,
        rotary_emb=getattr(base, "rotary_emb", None),
        hidden_size=base.config.hidden_size if hasattr(base, "config") else
                    model.config.hidden_size,
    )
