"""Spare-rank lifecycle (`liverecovery.md` §15).

Standard `torchrun` does not support adding a new rank to a running world, so
"spare" ranks are prelaunched at startup. They join the world process group
but skip the training loop, waiting for a `LEASE_SPARE` command. After the
spare-lifecycle / substrate unification (Item 2 of the FluidFT plan) the
spare consumes commands from the local rank-agent's `commands_after(seq)`
stream, which is fed by the substrate aggregator's per-rank command queue.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


def is_spare_rank(spare_ranks: list[int] | tuple[int, ...] | str | None) -> bool:
    """True if the current rank should remain dormant at startup."""
    rank_str = os.environ.get("RANK")
    if rank_str is None:
        return False
    rank = int(rank_str)
    if isinstance(spare_ranks, str):
        if not spare_ranks.strip():
            return False
        spare_ranks = [int(x) for x in spare_ranks.split(",") if x.strip()]
    if not spare_ranks:
        return False
    return rank in {int(r) for r in spare_ranks}


def parse_spare_ranks(spec: str | None) -> tuple[int, ...]:
    if not spec:
        return ()
    return tuple(int(x) for x in spec.replace(" ", "").split(",") if x)


@dataclass
class SpareLease:
    rank: int
    leased: bool
    replica_id: str | None = None
    replaces_rank: int | None = None
    metadata: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.metadata is None:
            self.metadata = {}


def _lease_from_record(rank: int, record: dict[str, Any]) -> SpareLease:
    return SpareLease(
        rank=rank,
        leased=True,
        replica_id=record.get("replica_id"),
        replaces_rank=(
            int(record["replaces_rank"])
            if record.get("replaces_rank") is not None
            else None
        ),
        metadata=dict(record.get("metadata") or {}),
    )


def _record_targets_match(rank: int, record: dict[str, Any]) -> bool:
    """A `lease_spare` command applies to this rank when target_ranks is empty
    (broadcast) or includes this rank."""
    targets = record.get("target_ranks") or ()
    if not targets:
        return True
    try:
        return int(rank) in {int(r) for r in targets}
    except (TypeError, ValueError):
        return False


def wait_for_lease(
    rank: int,
    *,
    poll_interval_s: float = 1.0,
    timeout_s: float | None = None,
    control_plane: Any | None = None,
) -> SpareLease:
    """Block on the substrate's per-rank command stream until this rank is leased.

    The aggregator promotes a `lease_spare` event into per-rank commands via
    `_enqueue_command_locked`. Each dormant spare consumes the local agent's
    `commands_after(seq)` and returns when it sees a record addressed to it
    (or a broadcast lease).

    The `control_plane` argument should be a
    :class:`fluidft.control.local_agent.LocalAgentControlPlane` instance — in
    practice ``session.control_plane`` from a ``fluid.session(control="auto")``
    block. If no control plane is available the call falls back to dormant
    spin behaviour: it waits ``timeout_s`` seconds and returns
    ``SpareLease(rank, leased=False)`` (the legacy semantics when
    ``FLUID_COORDINATOR_URL`` was unset).
    """

    if control_plane is None:
        # No substrate available — preserve the legacy "dormant spin" behaviour
        # so unit tests / local runs without a control plane don't hang.
        logger.info("rank %s is dormant; no control plane attached", rank)
        if timeout_s is not None:
            time.sleep(float(timeout_s))
        return SpareLease(rank=rank, leased=False)

    deadline = None if timeout_s is None else time.time() + float(timeout_s)
    last_seq = 0
    while True:
        try:
            records = control_plane.commands_after(last_seq) or []
        except Exception:  # pragma: no cover - transport hiccup; treat as empty
            records = []
        for record in records:
            seq = int(record.get("seq", 0))
            if seq > last_seq:
                last_seq = seq
            kind = str(record.get("kind") or record.get("command") or "").lower()
            if kind not in {"lease_spare", "lease"}:
                continue
            if not _record_targets_match(rank, record):
                continue
            return _lease_from_record(rank, record)
        if deadline is not None and time.time() > deadline:
            return SpareLease(rank=rank, leased=False)
        time.sleep(poll_interval_s)


__all__ = [
    "SpareLease",
    "is_spare_rank",
    "parse_spare_ranks",
    "wait_for_lease",
]
