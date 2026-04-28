"""Policy and AxisPolicy (grammar §6, §3 references).

Policies parameterize transitions: per-axis bounds, weighting rules, batch
mode, optimizer migration choice, propagation mode for boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional


# Grammar Definition 2.7: Propagation Mode (per-axis policy preference).
#   - "cohort": all groups along this axis change together (rectangular mesh
#     preserved). Always feasible; the safe default.
#   - "local":  only the group containing the failure changes; produces a
#     piecewise-rectangular (heterogeneous) mesh and requires the cross-mesh
#     aggregation protocol.
#   - "global": every group in the mesh is asked to change (degenerates to
#     "cohort" for a single-axis transition; included for completeness).
#
# The legacy literals "surface" / "absorb" / "split" are kept as aliases so
# existing callers keep working: surface -> cohort, absorb -> cohort,
# split -> local.
PropagationMode = Literal[
    "cohort", "local", "global", "surface", "absorb", "split"
]
BatchMode = Literal["FixedGlobal", "FixedLocal"]
OptRule = Literal["reshard", "reset", "rescale"]


_LEGACY_PROPAGATE = {"surface": "cohort", "absorb": "cohort", "split": "local"}


def _normalize_propagate(p: str) -> str:
    return _LEGACY_PROPAGATE.get(p, p)


@dataclass
class AxisPolicy:
    """Per-axis policy. Grammar §6 + Definition 2.7."""

    name: str
    min_size: int = 1
    max_size: Optional[int] = None
    bypass_thr: float = 0.5  # alpha threshold below which Bypass is preferred
    drop_thr: float = 0.3  # alpha below which DropUnit is preferred
    opt_rule: OptRule = "reshard"
    propagate: PropagationMode = "cohort"

    def propagate_normalized(self) -> str:
        """Return the canonical propagation mode (``cohort``/``local``/``global``)."""
        return _normalize_propagate(self.propagate)


@dataclass
class Policy:
    """Global policy across all axes plus framework-wide settings."""

    axes: dict[str, AxisPolicy] = field(default_factory=dict)
    batch_mode: BatchMode = "FixedLocal"
    # Heartbeat / detection thresholds (informational; the actual detector owns its own).
    heartbeat_timeout_s: float = 30.0
    # Whether to allow CheckpointFallback when no in-memory transition is feasible.
    allow_ckpt_fallback: bool = True

    @classmethod
    def default(cls) -> "Policy":
        return cls()

    def for_axis(self, axis_name: str) -> AxisPolicy:
        return self.axes.get(axis_name, AxisPolicy(name=axis_name))


__all__ = ["Policy", "AxisPolicy", "PropagationMode", "BatchMode", "OptRule"]
