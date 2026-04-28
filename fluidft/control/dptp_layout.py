"""DP x TP survivor layout helpers for benchmark recovery decisions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DpTpGroup:
    dp_rank: int
    ranks: tuple[int, ...]

    @property
    def tp_size(self) -> int:
        return len(self.ranks)


@dataclass(frozen=True)
class DpTpLayout:
    """Piecewise DP x TP layout after one or more rank losses.

    The layout keeps one replica group per original DP slot. A single TP-rank
    loss only shrinks that slot, so `dp=3,tp=4` with rank 11 lost becomes
    group widths `[4, 4, 3]`.
    """

    groups: tuple[DpTpGroup, ...]

    @classmethod
    def rectangular(cls, *, dp: int, tp: int) -> "DpTpLayout":
        return cls(
            tuple(
                DpTpGroup(
                    dp_rank=dp_rank,
                    ranks=tuple(dp_rank * tp + tp_rank for tp_rank in range(tp)),
                )
                for dp_rank in range(dp)
            )
        )

    @property
    def survivor_ranks(self) -> tuple[int, ...]:
        return tuple(rank for group in self.groups for rank in group.ranks)

    @property
    def tp_sizes(self) -> tuple[int, ...]:
        return tuple(group.tp_size for group in self.groups)

    def group_for_rank(self, rank: int) -> DpTpGroup | None:
        for group in self.groups:
            if rank in group.ranks:
                return group
        return None

    def local_tp_rank(self, rank: int) -> int | None:
        group = self.group_for_rank(rank)
        if group is None:
            return None
        return group.ranks.index(rank)

    def drop_rank(self, failed_rank: int) -> "DpTpLayout":
        return DpTpLayout(
            tuple(
                DpTpGroup(
                    dp_rank=group.dp_rank,
                    ranks=tuple(rank for rank in group.ranks if rank != failed_rank),
                )
                for group in self.groups
            )
        )

    def to_metadata(self) -> dict:
        return {
            "groups": [
                {"dp_rank": group.dp_rank, "ranks": list(group.ranks), "tp": group.tp_size}
                for group in self.groups
            ],
            "tp_sizes": list(self.tp_sizes),
            "survivor_ranks": list(self.survivor_ranks),
        }


__all__ = ["DpTpGroup", "DpTpLayout"]
