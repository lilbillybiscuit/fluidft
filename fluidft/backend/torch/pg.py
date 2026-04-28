"""ReconfigurableProcessGroup — fast PG rebuild.

Background. After a fault we need to rebuild process groups. Two paths:

  - **Graceful subset.** All current group members are still responsive; we
    want to drop some of them. PyTorch >= 2.4 provides `dist.split_group`,
    which routes to `ncclCommSplit` (NCCL >= 2.13). All parent ranks must
    enter the call collectively; ranks not in the new sub-list pass NOCOLOR
    and end up out of the new comm. Microsecond-class latency, no TCPStore
    bootstrap. **This is what we want for Preempt-driven shrinks and for any
    fault where the affected rank is still responsive enough to participate
    in one final collective.**

  - **Hard subset.** A rank has died/hung and cannot enter `split_group`. The
    parent comm is poisoned: any pending or future collective will hang. We
    must `abort()` the underlying NCCL communicator (TorchFT pattern, vendored
    here) and then bootstrap a fresh group via `new_group`. Multi-second cost
    dominated by TCPStore round-trips. **This is the price of recovery from a
    hard fault; ncclCommSplit cannot help.**

The wrapper picks the path automatically based on a `prefer_split` hint and on
whether `split_group` succeeds; on any failure we fall back to abort+new_group.

Vendored from torchft/process_group.py:466 (`ProcessGroupWrapper.configure`)
under the same license. Their abort-then-recreate sequence is the right shape
for fault tolerance; we extend it with the split fast-path.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    pass

log = logging.getLogger("fluidft.pg")


@dataclass
class ReconfigurableProcessGroup:
    """A reconfigurable wrapper around `torch.distributed.ProcessGroup`.

    Holds the latest underlying PG in `_underlying`. After a fault, call
    `configure(new_global_ranks=...)` to swap. Collective calls dispatch to
    the current underlying PG via `.underlying`.

    Threading: NOT safe for concurrent access during `configure`. Callers must
    `quiesce` first (see fluidft.backend.torch.ops.quiesce).
    """

    name: str
    parent_pg: Optional[Any] = None  # the group `_underlying` is a subset of
    _underlying: Optional[Any] = None
    backend: str = "nccl"
    last_path: str = ""  # "split" | "rebuild" | ""

    def configure(
        self,
        new_global_ranks: list[int],
        *,
        prefer_split: bool = True,
        split_partition: Optional[list[list[int]]] = None,
        timeout=None,
    ) -> None:
        """Rebuild the underlying PG to contain exactly `new_global_ranks`.

        new_global_ranks: global ranks (in default PG) that survive.
        split_partition: full split list-of-lists if `prefer_split` is True;
          if None, we infer it as `[new_global_ranks]` (single subgroup, all
          others receive NOCOLOR).
        """
        try:
            import torch
            import torch.distributed as dist
        except ImportError:
            log.warning("ReconfigurableProcessGroup.configure: torch.distributed unavailable")
            return

        # ---- Fast path: split_group via ncclCommSplit ----
        if prefer_split and self.backend == "nccl" and hasattr(dist, "split_group"):
            try:
                if split_partition is None:
                    # We need parent-group-relative ranks for split_group; if
                    # parent_pg is None, those equal global ranks.
                    if self.parent_pg is None:
                        split_partition = [list(new_global_ranks)]
                    else:
                        # Map global -> parent-group rank.
                        from torch.distributed.distributed_c10d import _world

                        gtg = _world.pg_group_ranks[self.parent_pg]
                        split_partition = [[gtg[r] for r in new_global_ranks]]
                new_pg = dist.split_group(
                    parent_pg=self.parent_pg,
                    split_ranks=split_partition,
                    timeout=timeout,
                )
                # split_group returns None for ranks not in any sub-list.
                self._underlying = new_pg
                self.last_path = "split"
                log.info(
                    f"PG[{self.name}] split_group OK -> "
                    f"{len(new_global_ranks)} ranks (fast path)"
                )
                return
            except Exception as exc:
                log.warning(
                    f"PG[{self.name}] split_group failed ({exc}); "
                    "falling back to abort+new_group"
                )

        # ---- Slow path: abort + new_group ----
        old = self._underlying
        if old is not None:
            try:
                if hasattr(old, "_get_backend"):
                    bk = old._get_backend(torch.device("cuda"))
                    if hasattr(bk, "abort"):
                        bk.abort()
                        log.info(f"PG[{self.name}] aborted old backend")
            except Exception as exc:
                log.warning(f"PG[{self.name}] abort failed: {exc}")

        new_pg = dist.new_group(ranks=list(new_global_ranks), backend=self.backend)
        self._underlying = new_pg
        self.last_path = "rebuild"
        log.info(
            f"PG[{self.name}] new_group OK -> "
            f"{len(new_global_ranks)} ranks (slow path)"
        )

    @property
    def underlying(self):
        return self._underlying

    def size(self) -> int:
        if self._underlying is None:
            return 0
        return self._underlying.size()


__all__ = ["ReconfigurableProcessGroup"]
