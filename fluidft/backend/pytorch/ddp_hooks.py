"""PyTorch DDP weighted aggregation hook for Fluid-RLC."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class WeightedDDPState:
    process_group: Any = None
    rank_to_weight: dict[int, float] = field(default_factory=dict)
    local_rank: int | None = None
    version: int = 0

    @property
    def total_weight(self) -> float:
        return sum(max(0.0, float(v)) for v in self.rank_to_weight.values())

    @property
    def local_weight(self) -> float:
        if self.local_rank is None:
            return 1.0
        return float(self.rank_to_weight.get(int(self.local_rank), 1.0))

    def update_weight(
        self,
        weight: float,
        total_weight: float | None = None,
        version: int | None = None,
    ) -> None:
        rank = int(self.local_rank or 0)
        self.rank_to_weight[rank] = float(weight)
        if total_weight is not None and not self.rank_to_weight:
            self.rank_to_weight[rank] = float(total_weight)
        if version is not None:
            self.version = int(version)

    def set_rank_weights(self, weights: dict[int, float], version: int | None = None) -> None:
        self.rank_to_weight = {int(k): float(v) for k, v in weights.items()}
        if version is not None:
            self.version = int(version)

    def state_dict(self) -> dict[str, Any]:
        return {
            "rank_to_weight": dict(self.rank_to_weight),
            "local_rank": self.local_rank,
            "version": self.version,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.rank_to_weight = {int(k): float(v) for k, v in state.get("rank_to_weight", {}).items()}
        self.local_rank = state.get("local_rank")
        self.version = int(state.get("version", 0))


def weighted_allreduce_hook(state: WeightedDDPState, bucket):
    """DDP comm hook implementing sample-count weighted gradient averaging."""

    import torch.distributed as dist

    buf = bucket.buffer()
    buf.mul_(state.local_weight)
    pg = state.process_group
    fut = dist.all_reduce(buf, group=pg, async_op=True).get_future()
    denom = state.total_weight
    if denom <= 0:
        denom = 1.0

    def finish(fut):
        value = fut.value()
        result = value[0] if isinstance(value, list) else buf
        result.div_(denom)
        return result

    return fut.then(finish)


def install_weighted_hook(ddp_module, state: WeightedDDPState) -> WeightedDDPState:
    if state.process_group is None:
        state.process_group = getattr(ddp_module, "process_group", None)
    ddp_module.register_comm_hook(state, weighted_allreduce_hook)
    return state


__all__ = ["WeightedDDPState", "install_weighted_hook", "weighted_allreduce_hook"]
