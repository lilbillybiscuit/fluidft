"""
fluidft.backend.torch -- the PyTorch + NCCL reference backend.

This package contains the framework-specific realization of Layer 4 for
PyTorch. It provides the reconfigurable process group, the ops (quiesce,
rebuild_groups, redistribute, migrate_opt, ...), the launcher, the pipeline
runtime, and the DDP weighted all-reduce hook.

Everything in this package is allowed to import torch. Nothing else in
fluidft should import this package directly except through the Backend ABC.

If torch is not installed, importing submodules of this package will fail
with the usual ModuleNotFoundError. The framework-neutral Layers 1-3
(fluidft.compute, fluidft.observe) are importable without torch.
"""

# We deliberately do NOT eagerly import submodules at package-load time,
# because several of them unconditionally `import torch` at module top
# level. That would make `import fluidft` impossible in a torch-free
# environment (e.g. JAX-only testing, CI for spec-level changes, a
# simulation-backend developer). Users who need a symbol from this
# package should import it explicitly from the appropriate submodule:
#
#   from fluidft.backend.torch.ops import quiesce, rebuild_groups
#   from fluidft.backend.torch.pg import ReconfigurableProcessGroup
#
# The top-level `fluidft` package re-exports the commonly-used symbols
# and is the recommended public surface for PyTorch users.

from fluidft.backend.torch.state import (
    state_from_module,
    tensors_from_module,
)

# PyTorchBackend is imported lazily because it imports torch at module
# load time; users in a torch-free environment can still import
# fluidft.backend.torch.state (pure helpers, torch only needed for dtype
# mapping inside a function).

def __getattr__(name: str):
    if name == "PyTorchBackend":
        from fluidft.backend.torch.backend import PyTorchBackend
        return PyTorchBackend
    if name == "PYTORCH_CAPABILITIES":
        from fluidft.backend.torch.backend import PyTorchBackend
        return PyTorchBackend().capabilities
    if name == "FluidDDP":
        from fluidft.backend.torch.fluid_ddp import FluidDDP
        return FluidDDP
    raise AttributeError(f"module 'fluidft.backend.torch' has no attribute {name!r}")


__all__ = [
    "PyTorchBackend",
    "PYTORCH_CAPABILITIES",
    "FluidDDP",
    "state_from_module",
    "tensors_from_module",
]
