"""Shared TrainingState factory used across unit tests."""

from __future__ import annotations

import fluidft as flft


def opt_meta_for(state):
    """Build OptimizerStateMeta entries matching the layout for every parameter."""
    out = {}
    for t in state.tensors:
        if t.role != "parameter":
            continue
        meta = flft.OptimizerStateMeta(fqn=t.fqn)
        for axis in state.mesh.axes:
            p = state.layout.placement(t.fqn, axis.name)
            meta.m_placement[axis.name] = p
            meta.v_placement[axis.name] = p
        out[t.fqn] = meta
    return out


def make_state(
    *,
    mesh_shape,
    mesh_dim_names,
    mesh_dim_types,
    tensors,
    placements=None,
    device_mem=None,
    micro_batch=1,
    devices=None,
):
    """Build a TrainingState without any torch dependency.

    placements: dict mapping (tensor_fqn, axis_name) -> Placement. If omitted,
    every (tensor, axis) defaults to Replicate. For Replicated/Staged axes the
    grammar (C5) requires Replicate placements, which is what the default is.
    """
    n = 1
    for s in mesh_shape:
        n *= s
    if device_mem is None:
        device_mem = 16 * (1024**3)
    if placements is None:
        placements = {}
    if devices is None:
        devices = [
            flft.Device(id=i, type="cuda", mem=device_mem, flops=8e12, node_id=0)
            for i in range(n)
        ]
    mesh = flft.TypedDeviceMesh(
        devices=devices,
        axes=[
            flft.Axis(name=n_, size=s_, type=t_)
            for n_, s_, t_ in zip(mesh_dim_names, mesh_shape, mesh_dim_types)
        ],
    )
    layout = flft.Layout(mesh=mesh, pi=dict(placements))
    state = flft.TrainingState(
        devices=list(devices),
        mesh=mesh,
        tensors=list(tensors),
        layout=layout,
        optimizer_state={},
        micro_batch_size=micro_batch,
    )
    state.optimizer_state = opt_meta_for(state)
    return state


def small_param(fqn="weight", shape=(2048, 2048), dtype="float32"):
    return flft.TensorMeta(fqn=fqn, shape=shape, dtype=dtype, role="parameter")
