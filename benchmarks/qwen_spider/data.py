"""Spider text-to-SQL data pipeline for Qwen-family SFT.

Returns a torch IterableDataset that yields padded (input_ids, attention_mask,
labels) tensors. Labels mask the prompt tokens with -100 so loss only flows
through the SQL completion. Real Spider rows from xlangai/spider on HF.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from datasets import load_dataset
from torch.utils.data import IterableDataset


PROMPT_TEMPLATE = (
    "You are a SQL assistant. Translate the user's question into a single SQL "
    "query for the database '{db_id}'. Output only the SQL.\n\n"
    "Question: {question}\nSQL:"
)


@dataclass
class SpiderConfig:
    split: str = "train"
    seed: int = 0
    max_len: int = 512
    pad_to_multiple_of: int = 8
    fixed_len: bool = False  # pad every batch to ``max_len`` exactly (PP stages need this)


def _format_pair(row: dict) -> tuple[str, str]:
    prompt = PROMPT_TEMPLATE.format(
        db_id=row["db_id"], question=row["question"].strip()
    )
    target = " " + row["query"].strip()
    return prompt, target


def _encode_pair(tokenizer, prompt: str, target: str, max_len: int) -> dict:
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
    eos = tokenizer.eos_token_id
    if eos is None:
        eos = tokenizer.pad_token_id
    full = p_ids + t_ids + [eos]
    labels = [-100] * len(p_ids) + t_ids + [eos]
    if len(full) > max_len:
        full = full[:max_len]
        labels = labels[:max_len]
    return {"ids": full, "labels": labels, "p_len": len(p_ids)}


def _collate(batch: list[dict], pad_id: int, pad_to: int, fixed_len: int | None = None) -> dict:
    if fixed_len is not None:
        max_len = fixed_len
    else:
        max_len = max(len(b["ids"]) for b in batch)
        if pad_to:
            max_len = ((max_len + pad_to - 1) // pad_to) * pad_to
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["ids"])
        input_ids[i, :L] = torch.tensor(b["ids"], dtype=torch.long)
        attention_mask[i, :L] = 1
        labels[i, :L] = torch.tensor(b["labels"], dtype=torch.long)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


class SpiderSFT(IterableDataset):
    """Streaming Spider SFT dataset.

    DP-aware: pass dp_rank and dp_world to shard rows across data-parallel
    replicas. TP/PP ranks within the same DP group must see the same shard,
    so they pass the same dp_rank.
    """

    def __init__(
        self,
        tokenizer,
        cfg: SpiderConfig | None = None,
        dp_rank: int = 0,
        dp_world: int = 1,
        batch_size: int = 1,
    ) -> None:
        self.tokenizer = tokenizer
        self.cfg = cfg or SpiderConfig()
        self.dp_rank = int(dp_rank)
        self.dp_world = max(1, int(dp_world))
        self.batch_size = int(batch_size)
        ds = load_dataset("xlangai/spider", split=self.cfg.split)
        self.rows = [
            _format_pair(r)
            for r in ds
            if isinstance(r.get("question"), str) and isinstance(r.get("query"), str)
        ]

    def __iter__(self):
        rng = random.Random(self.cfg.seed)
        order = list(range(len(self.rows)))
        rng.shuffle(order)
        order = [i for j, i in enumerate(order) if j % self.dp_world == self.dp_rank]
        pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )
        buf: list[dict] = []
        for i in order:
            prompt, target = self.rows[i]
            enc = _encode_pair(self.tokenizer, prompt, target, self.cfg.max_len)
            buf.append(enc)
            if len(buf) == self.batch_size:
                yield _collate(
                    buf, pad_id, self.cfg.pad_to_multiple_of,
                    fixed_len=(self.cfg.max_len if self.cfg.fixed_len else None),
                )
                buf = []
        if buf:
            yield _collate(
                buf, pad_id, self.cfg.pad_to_multiple_of,
                fixed_len=(self.cfg.max_len if self.cfg.fixed_len else None),
            )
