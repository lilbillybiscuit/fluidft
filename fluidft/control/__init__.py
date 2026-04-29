"""FluidFT control-plane helpers for external fault-injection benchmarks."""

import warnings

warnings.warn(
    "fluidft.control is deprecated by the Fluid-RLC replacement. "
    "Use fluidft.runtime.Coordinator, fluidrun, and fluidctl.",
    DeprecationWarning,
    stacklevel=2,
)

from fluidft.control.client import ControlClient
from fluidft.control.protocol import ControlEventKind, RecoveryProposal

__all__ = ["ControlClient", "ControlEventKind", "RecoveryProposal"]
