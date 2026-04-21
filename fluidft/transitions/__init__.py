"""Transition base + the seven transition operators (grammar §4).

Each transition exposes:
  - `is_valid(state) -> bool`: structural feasibility (calls into the axis-type
    operations from grammar Definition 2.3).
  - `plan(state) -> list[str]`: ordered list of migration-op names (the §6
    Plans table). Used by the cost model and for tracing.
  - `apply(state) -> TransitionResult`: returns a new TrainingState that the
    planner can then validate end-to-end via `validate(...)`. The new state
    is a *logical* result; runtime mutation of underlying torch state happens
    in `Session.commit()`, which dispatches plan ops to `fluidft.ops`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from fluidft.state import TrainingState

from fluidft.transitions.bypass import Bypass
from fluidft.transitions.ckpt_fallback import CheckpointFallback
from fluidft.transitions.drop_unit import DropUnit
from fluidft.transitions.grow import Grow
from fluidft.transitions.rebalance import Rebalance
from fluidft.transitions.shrink import Shrink
from fluidft.transitions.swap import Swap


@dataclass
class TransitionResult:
    """Outcome of applying a transition.

    new_state: the resulting TrainingState (None if the transition failed
      pre-realization or is purely a runtime adjustment with no static effect).
    plan: ordered list of op-name strings, for tracing / cost attribution.
    duration_s: wall-clock seconds (filled by the executor; 0 for pure planning).
    """

    new_state: Optional["TrainingState"]
    plan: list[str]
    duration_s: float = 0.0


__all__ = [
    "TransitionResult",
    "Shrink",
    "Grow",
    "DropUnit",
    "Rebalance",
    "Swap",
    "Bypass",
    "CheckpointFallback",
]
