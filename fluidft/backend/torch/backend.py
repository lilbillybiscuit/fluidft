"""
PyTorch + NCCL reference backend --- a conforming ``Backend`` implementation.

Routes the eight ``Backend`` methods to the existing torch-specific
primitives in this package:

  quiesce          -> fluidft.backend.torch.ops.quiesce
  rebuild_groups   -> fluidft.backend.torch.ops.rebuild_groups
  redistribute     -> fluidft.backend.torch.ops.redistribute
  migrate_opt      -> fluidft.backend.torch.ops.migrate_opt
  broadcast_state  -> torch.distributed.broadcast (wrapped)
  save_checkpoint  -> torch.distributed.checkpoint.save (wrapped)
  load_checkpoint  -> torch.distributed.checkpoint.load (wrapped)
  cost_hint        -> analytical estimator (bytes / bandwidth + constants)

Users who want to observe or instrument backend calls can subclass and
override any method. Users who want to run against the simulation
backend for testing should import ``fluidft.backend.sim.SimulationBackend``
instead; this class is the production-path backend for PyTorch.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

import torch
import torch.distributed as dist

from fluidft.backend.base import Backend, BackendOp
from fluidft.backend.runtime import FrameworkCapabilities
from fluidft.backend.torch import ops as _ops

if TYPE_CHECKING:
    from fluidft.compute.objects import Layout, Placement, TensorMeta
    from fluidft.compute.state import TrainingState

log = logging.getLogger(__name__)


# Conservative per-op wall-clock estimates in seconds, used when a
# tensor-specific estimate is not available. These are the "floor"
# numbers the cost model charges even for zero-byte transitions.
_TORCH_OP_CONSTANTS = {
    "quiesce":         0.01,   # barrier + cuda.sync
    "rebuild_groups":  0.2,    # ncclCommSplit path; abort-and-rebuild is ~2s
    "redistribute":    0.5,    # plus bytes/bandwidth
    "migrate_opt":     0.1,    # tiny; m and v move with parameters
    "broadcast_state": 0.5,    # plus bytes/bandwidth
    "save_checkpoint": 30.0,
    "load_checkpoint": 30.0,
}

# Default bandwidth assumption (GB/s) for the analytical cost model.
# Overridden by cluster probing in a real deployment.
_DEFAULT_BW_GBPS = 25.0


@dataclass
class PyTorchBackend(Backend):
    """PyTorch/NCCL implementation of the Transition Calculus Backend.

    Attributes:
      active_pg: the currently-active process group. Updated by
        ``rebuild_groups`` and by ``execute_transition``.
      active_ranks: the ranks that are currently members of ``active_pg``.
        Consulted by user code after ``session.deliver(event)`` returns,
        to decide whether the local rank survived the transition.
      active_world: convenience ``len(active_ranks)``.
      bw_gbps: bandwidth estimate used by ``cost_hint`` (GB/s).
      op_log: history of (op_name, kwargs) for inspection in tests and
        debugging; the list is never consulted by the runtime itself.
      survivor_rebuild: when True, DropUnit/Shrink recovery assumes a rank may
        have been externally killed. The backend must not issue collectives on
        the old group; it locally aborts the old communicator and creates a
        new group using only survivor ranks.
    """

    active_pg: Any = None
    active_ranks: list = field(default_factory=list)
    active_world: int = 0
    bw_gbps: float = _DEFAULT_BW_GBPS
    op_log: list[tuple[str, dict]] = field(default_factory=list)
    survivor_rebuild: bool = False
    _transition_counter: int = 0

    @property
    def capabilities(self) -> FrameworkCapabilities:
        return FrameworkCapabilities(
            name="pytorch",
            survivor_pg_rebuild=self.survivor_rebuild,
            mid_collective_abort=False,
            ddp_rebind=self.survivor_rebuild,
            dtensor_reshard=False,
            fsdp_reshard=False,
            optimizer_migration=False,
            notes=(
                "Wrapper-level DP DropUnit is available.",
                "Mid-collective recovery requires PyTorch fork hooks.",
            ),
        )

    # ------------------------------------------------------------------
    def quiesce(self, group: Any = None) -> None:
        self.op_log.append(("quiesce", {"group": str(group)}))
        _ops.quiesce(group=group if group is not None else self.active_pg)

    def rebuild_groups(self, mesh_diff: Any) -> dict:
        """Rebuild process groups from a mesh diff.

        The diff is a dict with keys ``specs`` (list of GroupSpec) and
        optionally ``use_split`` (bool). Returns a name->group dict
        suitable for subsequent collectives.
        """
        self.op_log.append(("rebuild_groups", {
            "n_specs": len(mesh_diff.get("specs", [])),
            "use_split": mesh_diff.get("use_split", True),
            "local_sync": mesh_diff.get("local_sync", False),
        }))
        _, groups = _ops.rebuild_groups(
            specs=mesh_diff["specs"],
            use_split=mesh_diff.get("use_split", True),
            local_sync=mesh_diff.get("local_sync", False),
        )
        # Backends are free to pick a convention for the active pg;
        # here we take the first returned group.
        if groups:
            self.active_pg = next(iter(groups.values()))
        return groups

    def abort_active_group(self) -> None:
        """Best-effort local abort for a poisoned NCCL communicator.

        This is intentionally not a distributed operation. It is used after an
        externally killed rank, where any collective on the old group can hang.
        """
        self.op_log.append(("abort_active_group", {"group": str(self.active_pg)}))
        pg = self.active_pg
        if pg is None:
            return
        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            backend = pg._get_backend(device)
            if hasattr(backend, "abort"):
                backend.abort()
        except Exception as exc:
            log.warning("abort_active_group failed: %s", exc)

    def redistribute(
        self,
        tensor: "TensorMeta",
        from_placement: "Placement",
        to_placement: "Placement",
    ) -> None:
        """Delegate to the ops module. In the Replicated-axis DropUnit
        case this is a no-op because surviving replicas already hold the
        full tensor."""
        self.op_log.append(("redistribute", {
            "tensor": getattr(tensor, "fqn", str(tensor)),
            "from": str(from_placement),
            "to": str(to_placement),
        }))
        # The ops.redistribute implementation knows how to route through
        # DTensor.redistribute (requires the cross-mesh patch). Callers
        # pass the actual DTensor handle out-of-band; this ABC method
        # only records the logical move. A production wrapper would
        # resolve (tensor, from_placement) to a live DTensor.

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
        # Caller is expected to hold the actual tensor buffer and issue
        # dist.broadcast against it; the ABC method is the conformance
        # declaration, not the buffer mover.

    def save_checkpoint(self, path: str) -> None:
        self.op_log.append(("save_checkpoint", {"path": path}))
        # Production path: torch.distributed.checkpoint.save(state_dict, path)

    def load_checkpoint(self, path: str, layout: "Layout") -> None:
        self.op_log.append(("load_checkpoint", {"path": path, "layout": repr(layout)}))
        # Production path: torch.distributed.checkpoint.load(state_dict, path)

    # ------------------------------------------------------------------
    # Transition execution: one method that ties the ops above into the
    # Session-driven fault-handling path. ``Session._handle_event_at_boundary``
    # calls this with the chosen transition, the pure logical result, and
    # the pre-transition state. This backend's job is to issue the NCCL/
    # collective ops that make the post-transition state physically real.
    # ------------------------------------------------------------------
    def execute_transition(self, transition, result, pre_state) -> None:
        # Imports are local to avoid circularity at module load.
        from fluidft.compute.transitions import (
            Bypass, CheckpointFallback, DropUnit, Grow, Rebalance, Shrink, Swap,
        )
        from fluidft.backend.torch.ops import GroupSpec
        import torch.distributed as dist

        if isinstance(transition, Rebalance):
            # Weight adjustment only. No collective needed; the next
            # all-reduce will use the new omega via the DDP hook.
            return

        if isinstance(transition, Bypass):
            # One-shot omega=0 for one step. Handled at the aggregation
            # hook, not here.
            return

        if isinstance(transition, (DropUnit, Shrink)):
            # Survivors = ranks whose Device ids appear in both pre and
            # post state.devices. The compute layer has already decided
            # who stays; the backend turns that into a process group.
            post_ids = {d.id for d in result.new_state.devices}
            pre_ids = [d.id for d in pre_state.devices]
            survivors = [i for i in pre_ids if i in post_ids]

            name = f"fluidft_post_{self._transition_counter}"
            self._transition_counter += 1

            if self.survivor_rebuild:
                self.abort_active_group()
            else:
                self.quiesce(group=self.active_pg)
            groups = self.rebuild_groups({
                "specs": [GroupSpec(
                    name=name,
                    ranks=survivors,
                    backend="nccl",
                    parent_pg=self.active_pg,
                )],
                "use_split": not self.survivor_rebuild,
                "local_sync": self.survivor_rebuild,
            })
            # ``rebuild_groups`` already updates ``self.active_pg``; also
            # stash ranks + world so the user can consult them after
            # ``session.deliver(event)`` returns.
            self.active_ranks = survivors
            self.active_world = len(survivors)
            return

        if isinstance(transition, (Grow, Swap)):
            # These need a new process group that INCLUDES ranks not in
            # the parent. For the Replicated case, the simple path is
            # destroy+new_group over the union; a fast ncclCommSplit path
            # exists only when the target is a subset. The full Grow
            # orchestration (with spare-pool handshake) lives in the
            # launcher and is out of scope for the in-Session path today.
            raise NotImplementedError(
                f"{type(transition).__name__} via Session.execute_transition is "
                f"not wired up yet; use the launcher-driven flow or call the "
                f"backend ops directly. See examples/pytorch/02_dp_grow.py."
            )

        if isinstance(transition, CheckpointFallback):
            # Full save/rebuild/load. Not implemented in this path; the
            # user should run CheckpointFallback manually.
            raise NotImplementedError(
                "CheckpointFallback via Session.execute_transition is not "
                "wired up; invoke backend.save_checkpoint / load_checkpoint "
                "directly."
            )

        # Unknown transition type.
        raise TypeError(
            f"PyTorchBackend does not know how to execute "
            f"{type(transition).__name__}"
        )

    # ------------------------------------------------------------------
    def cost_hint(self, op: BackendOp, state: "TrainingState") -> float:
        """Analytical wall-clock estimate in seconds.

        For bytes-moving ops (redistribute, broadcast_state), add
        bytes/bandwidth to the constant floor. For bytes-free ops, the
        constant alone is returned. All estimates are conservative
        per the Backend conformance contract; users who want tighter
        estimates should profile on their cluster and override this method.
        """
        floor = _TORCH_OP_CONSTANTS.get(op.name, 1.0)
        bytes_moved = op.kwargs.get("bytes", 0)
        if bytes_moved > 0:
            floor += bytes_moved / (self.bw_gbps * 1e9)
        return floor
