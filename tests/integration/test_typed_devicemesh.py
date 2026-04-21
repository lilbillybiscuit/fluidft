"""Integration test for the patched torch.distributed.DeviceMesh.

Verifies:
  1. The patched `init_device_mesh` accepts `mesh_dim_types` and round-trips
     it via `mesh.mesh_dim_types` and `mesh.axis_types`.
  2. `fluidft.init_typed_mesh` correctly translates fluidft.AxisType objects
     into torch's lowercase string vocabulary and produces a usable mesh.
  3. Backwards compatibility: omitting `mesh_dim_types` still works.

These tests run on CPU using the gloo backend; no GPU required.
"""

from __future__ import annotations

import os
import socket

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def single_rank_pg():
    port = _free_port()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    dist.init_process_group(backend="gloo")
    try:
        yield
    finally:
        dist.destroy_process_group()


def test_patched_devicemesh_roundtrips_dim_types(single_rank_pg):
    mesh = dist.init_device_mesh(
        "cpu",
        (1,),
        mesh_dim_names=("dp",),
        mesh_dim_types=("replicated",),
    )
    assert mesh.mesh_dim_types == ("replicated",)
    assert mesh.axis_types == {"dp": "replicated"}


def test_patched_devicemesh_2d(single_rank_pg):
    mesh = dist.init_device_mesh(
        "cpu",
        (1, 1),
        mesh_dim_names=("dp", "tp"),
        mesh_dim_types=("replicated", "sharded"),
    )
    assert mesh.mesh_dim_types == ("replicated", "sharded")
    assert mesh.axis_types == {"dp": "replicated", "tp": "sharded"}


def test_patched_devicemesh_rejects_bad_type(single_rank_pg):
    with pytest.raises(ValueError, match="mesh_dim_types entries must be"):
        dist.init_device_mesh(
            "cpu",
            (1,),
            mesh_dim_names=("x",),
            mesh_dim_types=("garbage",),
        )


def test_patched_devicemesh_rejects_length_mismatch(single_rank_pg):
    with pytest.raises(RuntimeError, match="same length"):
        dist.init_device_mesh(
            "cpu",
            (1,),
            mesh_dim_names=("x",),
            mesh_dim_types=("replicated", "sharded"),
        )


def test_backwards_compat_no_dim_types(single_rank_pg):
    mesh = dist.init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))
    assert mesh.mesh_dim_types is None
    assert mesh.axis_types == {}


def test_fluidft_init_typed_mesh_translates_axis_objects(single_rank_pg):
    """fluidft.init_typed_mesh -> .name.lower() -> torch."""
    import fluidft

    typed = fluidft.init_typed_mesh(
        "cpu",
        (1, 1),
        mesh_dim_names=("dp", "tp"),
        mesh_dim_types=(fluidft.Replicated(), fluidft.Sharded()),
    )

    assert typed.shape == (1, 1)
    assert typed.axis_names == ("dp", "tp")
    assert isinstance(typed.axis("dp").type, fluidft.Replicated)
    assert isinstance(typed.axis("tp").type, fluidft.Sharded)

    torch_mesh = typed._torch_mesh
    assert torch_mesh is not None
    assert torch_mesh.mesh_dim_types == ("replicated", "sharded")
    assert torch_mesh.axis_types == {"dp": "replicated", "tp": "sharded"}
