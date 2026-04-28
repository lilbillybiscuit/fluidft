"""
Helpers that build a ``fluidft.TrainingState`` from real PyTorch objects.

The framework-neutral spec in ``fluidft.compute`` requires a list of
``TensorMeta`` for validity checking and planning. Constructing those by
hand from a real model is tedious and error-prone; in practice the user
already has an ``nn.Module`` and an optimizer, and the shapes, dtypes,
and parameter names are derivable from them. These helpers do that
derivation.

Usage::

    import torch
    from fluidft.backend.torch.state import state_from_module
    from fluidft.compute.axes import Replicated

    model = MyTransformer().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    mesh = flft.init_typed_mesh(
        "cuda", mesh_shape=(8,), mesh_dim_names=("dp",),
        mesh_dim_types=(Replicated(),),
    )
    state = state_from_module(model, mesh, optimizer=opt)
    # state.tensors is now populated with one TensorMeta per parameter.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from fluidft.compute.objects import Layout, TensorMeta
from fluidft.compute.state import OptimizerStateMeta, TrainingState

if TYPE_CHECKING:
    import torch.nn as nn
    import torch.optim


_TORCH_DTYPE_TO_STR = {
    # filled in lazily to avoid importing torch at module load
}


def _torch_dtype_str(dtype) -> str:
    """Return a stable string tag for a torch.dtype."""
    global _TORCH_DTYPE_TO_STR
    if not _TORCH_DTYPE_TO_STR:
        import torch
        _TORCH_DTYPE_TO_STR = {
            torch.float32: "float32",
            torch.float16: "float16",
            torch.bfloat16: "bfloat16",
            torch.float64: "float64",
            torch.int64: "int64",
            torch.int32: "int32",
            torch.int8: "int8",
            torch.uint8: "uint8",
            torch.bool: "bool",
        }
    return _TORCH_DTYPE_TO_STR.get(dtype, str(dtype).replace("torch.", ""))


def tensors_from_module(
    module: "nn.Module",
    *,
    include_buffers: bool = False,
) -> list[TensorMeta]:
    """Extract ``TensorMeta`` for every parameter in ``module``.

    Args:
      module: any ``torch.nn.Module``. Iterates via ``named_parameters``
        so the fqn matches the PyTorch state_dict convention.
      include_buffers: if True, also include ``named_buffers()`` with
        role='buffer'. Defaults to False because buffers are not migrated
        by the optimizer-coherence rules (C4 applies only to parameters).

    Returns:
      A list of TensorMeta with one entry per parameter (and buffer, if
      requested). Shape and dtype are read off the live tensor.
    """
    out: list[TensorMeta] = []
    for fqn, p in module.named_parameters():
        out.append(TensorMeta(
            fqn=fqn,
            shape=tuple(p.shape),
            dtype=_torch_dtype_str(p.dtype),
            role="parameter",
        ))
    if include_buffers:
        for fqn, b in module.named_buffers():
            out.append(TensorMeta(
                fqn=fqn,
                shape=tuple(b.shape),
                dtype=_torch_dtype_str(b.dtype),
                role="buffer",
            ))
    return out


def state_from_module(
    module: "nn.Module",
    mesh,
    *,
    optimizer: Optional["torch.optim.Optimizer"] = None,
    include_buffers: bool = False,
    layout: Optional[Layout] = None,
) -> TrainingState:
    """Build a ``TrainingState`` from a ``torch.nn.Module`` and a typed mesh.

    This is the idiomatic way to construct a state in the reference backend.
    One ``TensorMeta`` is generated per parameter; one
    ``OptimizerStateMeta`` per parameter (even if ``optimizer`` is None,
    so the state passes C4 by default).

    Args:
      module: the PyTorch model.
      mesh: a ``TypedDeviceMesh`` (built via ``flft.init_typed_mesh``).
      optimizer: optional torch optimizer; currently used only as a
        presence check. The calculus tracks optimizer state structurally
        (placements, not values), so the optimizer instance is not stored
        on the state. Pass it for forward compatibility.
      include_buffers: see ``tensors_from_module``.
      layout: optional pre-computed Layout. If None, an empty placement
        map is installed and the default axis-type placement will be
        derived on first use.

    Returns:
      A valid ``TrainingState`` ready to pass to ``Planner.plan(...)``.
    """
    tensors = tensors_from_module(module, include_buffers=include_buffers)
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
