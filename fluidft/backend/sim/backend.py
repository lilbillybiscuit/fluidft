"""
Simulation backend: no-op implementation of the Backend interface for
CPU-only conformance testing of the framework-neutral Layers 1-3.

Every operation records what was asked of it into an op log, updates
synthetic cost counters, and returns. Tests under tests/spec/ verify
that (a) the planner produces the expected plan for each event, and
(b) the plan's ops execute without error against this backend.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from fluidft.backend.base import Backend, BackendOp

if TYPE_CHECKING:
    from fluidft.compute.objects import Layout, Placement, TensorMeta
    from fluidft.compute.state import TrainingState

log = logging.getLogger(__name__)


@dataclass
class SimulationBackend(Backend):
    """No-op backend that records every operation for inspection.

    Attributes:
        op_log: ordered list of (op_name, kwargs) tuples applied since
            the last `reset()`.
        cost_per_op: synthetic cost in seconds per op name, used by
            `cost_hint`. Configurable per instance.
    """

    op_log: list[tuple[str, dict]] = field(default_factory=list)
    cost_per_op: dict[str, float] = field(default_factory=lambda: {
        "quiesce": 0.01,
        "rebuild_groups": 0.2,
        "redistribute": 1.0,
        "migrate_opt": 0.5,
        "broadcast_state": 1.0,
        "save_checkpoint": 30.0,
        "load_checkpoint": 30.0,
    })

    def reset(self) -> None:
        self.op_log.clear()

    # ------------------------------------------------------------------
    def quiesce(self, group: Any) -> None:
        self.op_log.append(("quiesce", {"group": group}))

    def rebuild_groups(self, mesh_diff: Any) -> dict:
        self.op_log.append(("rebuild_groups", {"mesh_diff": mesh_diff}))
        return {"_sim_group": None}

    def redistribute(
        self,
        tensor: "TensorMeta",
        from_placement: "Placement",
        to_placement: "Placement",
    ) -> None:
        self.op_log.append(("redistribute", {
            "tensor": getattr(tensor, "fqn", str(tensor)),
            "from_placement": str(from_placement),
            "to_placement": str(to_placement),
        }))

    def migrate_opt(self, tensor: "TensorMeta", rule: str) -> None:
        self.op_log.append(("migrate_opt", {
            "tensor": getattr(tensor, "fqn", str(tensor)),
            "rule": rule,
        }))

    def broadcast_state(
        self,
        tensor: "TensorMeta",
        src_rank: int,
        dst_ranks: list[int],
    ) -> None:
        self.op_log.append(("broadcast_state", {
            "tensor": getattr(tensor, "fqn", str(tensor)),
            "src_rank": src_rank,
            "dst_ranks": list(dst_ranks),
        }))

    def save_checkpoint(self, path: str) -> None:
        self.op_log.append(("save_checkpoint", {"path": path}))

    def load_checkpoint(self, path: str, layout: "Layout") -> None:
        self.op_log.append(("load_checkpoint", {
            "path": path,
            "layout": repr(layout),
        }))

    def cost_hint(self, op: BackendOp, state: "TrainingState") -> float:
        """Conservative per-op cost. Real backends should profile; the
        simulation backend uses the configured `cost_per_op` table."""
        return self.cost_per_op.get(op.name, 1.0)
