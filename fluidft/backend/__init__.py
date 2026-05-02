"""Framework integration protocols and backend helpers."""

from fluidft.backend.runtime import (
    BoundaryPhase,
    FrameworkCapabilities,
    LayoutPlan,
    RecoveryEvent,
    RecoveryRuntime,
    TensorLayoutChange,
)

__all__ = [
    "BoundaryPhase",
    "FrameworkCapabilities",
    "LayoutPlan",
    "RecoveryEvent",
    "RecoveryRuntime",
    "TensorLayoutChange",
]
