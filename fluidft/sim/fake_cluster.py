"""Small fake cluster helpers for planner tests and demos."""

from __future__ import annotations

from fluidft.api.policy import RecoveryPolicy
from fluidft.core.state import LayoutState, simple_dp_state


def fake_dp_cluster(world_size: int, policy: RecoveryPolicy | None = None) -> LayoutState:
    return simple_dp_state(world_size, policy=policy or RecoveryPolicy())


__all__ = ["fake_dp_cluster"]
