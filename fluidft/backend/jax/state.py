"""
Helpers that build a ``fluidft.TrainingState`` from real JAX objects.

JAX models are pytrees of arrays. This module walks a parameter pytree
and generates one ``TensorMeta`` per leaf, using the path through the
pytree as the fully-qualified name.

Usage::

    import jax
    from fluidft.backend.jax.state import state_from_params

    params = init_params(jax.random.key(0))  # your init fn
    state = state_from_params(params, mesh)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

import jax
import jax.numpy as jnp

from fluidft.compute.objects import Layout, TensorMeta
from fluidft.compute.state import OptimizerStateMeta, TrainingState

if TYPE_CHECKING:
    pass


def _path_to_fqn(path) -> str:
    """Convert a pytree path (as returned by jax.tree_util.tree_flatten_with_path)
    into a dotted fully-qualified name suitable for TensorMeta.fqn."""
    parts: list[str] = []
    for entry in path:
        # Each entry is a jax.tree_util.KeyEntry subclass. Use its key/idx.
        name = getattr(entry, "name", None) or getattr(entry, "key", None)
        idx = getattr(entry, "idx", None)
        if name is not None:
            parts.append(str(name))
        elif idx is not None:
            parts.append(str(idx))
        else:
            parts.append(str(entry))
    return ".".join(parts) if parts else "param"


def _jax_dtype_str(dtype) -> str:
    """Return a stable string tag for a jax/numpy dtype."""
    try:
        return jnp.dtype(dtype).name
    except Exception:
        return str(dtype)


def tensors_from_params(params: Any) -> list[TensorMeta]:
    """Extract ``TensorMeta`` for every leaf array in a JAX pytree.

    The fqn is the dotted path through the pytree (e.g. ``block0.w1``
    for ``params['block0']['w1']``). Shapes and dtypes come from each
    leaf's ``shape`` and ``dtype``.
    """
    leaves_with_path, _ = jax.tree_util.tree_flatten_with_path(params)
    out: list[TensorMeta] = []
    for path, leaf in leaves_with_path:
        out.append(TensorMeta(
            fqn=_path_to_fqn(path),
            shape=tuple(leaf.shape),
            dtype=_jax_dtype_str(leaf.dtype),
            role="parameter",
        ))
    return out


def state_from_params(
    params: Any,
    mesh,
    *,
    layout: Optional[Layout] = None,
) -> TrainingState:
    """Build a ``TrainingState`` from a JAX parameter pytree and a typed mesh.

    The idiomatic way to construct a state in the JAX backend.

    Args:
      params: a pytree of jax.Array leaves (parameters).
      mesh: a ``TypedDeviceMesh``.
      layout: optional pre-computed Layout. If None, an empty placement
        map is installed.

    Returns:
      A valid ``TrainingState`` ready for the planner.
    """
    tensors = tensors_from_params(params)
    devices = list(mesh.devices)
    if layout is None:
        layout = Layout(mesh=mesh, pi={})
    opt_state = {t.fqn: OptimizerStateMeta(fqn=t.fqn) for t in tensors}
    return TrainingState(
        devices=devices,
        mesh=mesh,
        tensors=tensors,
        layout=layout,
        optimizer_state=opt_state,
    )
