"""
fluidft.backend.jax -- JAX proof-of-concept backend.

Status: functional POC. Scope is DropUnit on a Replicated axis in a
pjit-annotated toy model; the full set of seven transitions on all three
axis types is future work. The purpose of the POC is to demonstrate that
the Backend ABC admits a second framework --- not to deliver production
JAX fault tolerance.

See grammar/main.tex, Section "JAX Backend (Proof of Concept)" and the
Future Work section for scope and intent.

If jax is not installed, importing submodules of this package will fail
with ModuleNotFoundError. The framework-neutral Layers 1-3 are
importable without jax.
"""

from fluidft.backend.jax.backend import JaxBackend
from fluidft.backend.jax.state import state_from_params, tensors_from_params

JAX_CAPABILITIES = JaxBackend().capabilities

__all__ = [
    "JAX_CAPABILITIES",
    "JaxBackend",
    "state_from_params",
    "tensors_from_params",
]
