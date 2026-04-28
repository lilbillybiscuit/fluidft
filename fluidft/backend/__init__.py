"""
fluidft.backend -- Layer 4 of the Transition Calculus.

Execution backends realize the Transition Calculus on a specific framework.
A backend implements the Backend interface (see fluidft.backend.base) and
is free to use framework-specific primitives (torch.distributed, jax.sharding,
Ray, Pathways, etc.).

The reference backend targets PyTorch + NCCL (fluidft.backend.torch). A JAX
proof-of-concept lives in fluidft.backend.jax. A simulation backend for
CPU-only conformance testing lives in fluidft.backend.sim.

See grammar/main.tex, Section "Layer 4 -- Execution Backend".
"""

from fluidft.backend.base import Backend, BackendOp
from fluidft.backend.runtime import (
    BoundaryPhase,
    FrameworkCapabilities,
    LayoutPlan,
    RecoveryEvent,
    RecoveryRuntime,
    TensorLayoutChange,
)

__all__ = [
    "Backend",
    "BackendOp",
    "BoundaryPhase",
    "FrameworkCapabilities",
    "LayoutPlan",
    "RecoveryEvent",
    "RecoveryRuntime",
    "TensorLayoutChange",
]
