"""Variable-work distributed sampler for Fluid-RLC."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterator, Sized


@dataclass
class FluidDistributedSampler:
    dataset: Sized
    rank: int
    world_size: int
    global_batch: int
    batch_mode: str = "fixed_global"
    seed: int = 0
    drop_last: bool = False
    epoch: int = 0
    cursor: int = 0
    weights: dict[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.weights:
            self.weights = {rank: 1.0 for rank in range(self.world_size)}

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def set_rank_weights(self, weights: dict[int, float]) -> None:
        self.weights = {int(k): max(0.0, float(v)) for k, v in weights.items()}

    def local_batch_size(self) -> int:
        if self.batch_mode == "fixed_micro":
            return int(self.global_batch)
        total = sum(self.weights.get(rank, 0.0) for rank in range(self.world_size))
        if total <= 0:
            return 0
        raw = self.global_batch * self.weights.get(self.rank, 0.0) / total
        return int(math.floor(raw))

    def __iter__(self) -> Iterator[int]:
        n = len(self.dataset)
        indices = list(range(n))
        start = self.cursor
        local = self.local_batch_size()
        step_size = self.global_batch if self.batch_mode == "fixed_global" else self.global_batch * self.world_size
        while start < n:
            step_indices = indices[start : start + step_size]
            offset = 0
            for rank in range(self.world_size):
                if self.batch_mode == "fixed_micro":
                    count = self.global_batch if self.weights.get(rank, 0.0) > 0 else 0
                else:
                    count = _rank_count(rank, self.world_size, self.global_batch, self.weights)
                if rank == self.rank:
                    for item in step_indices[offset : offset + count]:
                        yield item
                offset += count
            start += step_size
            self.cursor = start
            if local == 0 and self.weights.get(self.rank, 0.0) == 0.0:
                continue

    def __len__(self) -> int:
        if self.global_batch <= 0:
            return 0
        step_size = self.global_batch if self.batch_mode == "fixed_global" else self.global_batch * self.world_size
        steps = len(self.dataset) // step_size
        if len(self.dataset) % step_size and not self.drop_last:
            steps += 1
        return steps * self.local_batch_size()

    def state_dict(self) -> dict:
        return {
            "epoch": self.epoch,
            "cursor": self.cursor,
            "batch_mode": self.batch_mode,
            "global_batch": self.global_batch,
            "weights": dict(self.weights),
        }

    def load_state_dict(self, state: dict) -> None:
        self.epoch = int(state.get("epoch", 0))
        self.cursor = int(state.get("cursor", 0))
        self.batch_mode = str(state.get("batch_mode", self.batch_mode))
        self.global_batch = int(state.get("global_batch", self.global_batch))
        self.weights = {int(k): float(v) for k, v in state.get("weights", {}).items()}


def _rank_count(rank: int, world_size: int, global_batch: int, weights: dict[int, float]) -> int:
    total = sum(weights.get(r, 0.0) for r in range(world_size))
    if total <= 0:
        return 0
    raw = global_batch * weights.get(rank, 0.0) / total
    counts = [int(math.floor(global_batch * weights.get(r, 0.0) / total)) for r in range(world_size)]
    remainder = global_batch - sum(counts)
    order = sorted(range(world_size), key=lambda r: weights.get(r, 0.0), reverse=True)
    for r in order[:remainder]:
        counts[r] += 1
    return counts[rank]


__all__ = ["FluidDistributedSampler"]
