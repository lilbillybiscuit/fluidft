"""Deterministic process-group spec helpers."""

from __future__ import annotations

from fluidft.core.state import ProcessGroupSpec


def ordered_group_specs(groups: list[ProcessGroupSpec]) -> tuple[ProcessGroupSpec, ...]:
    return tuple(sorted(groups, key=lambda g: (g.epoch, g.creation_order, g.id)))


__all__ = ["ordered_group_specs"]
