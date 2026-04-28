"""
Conformance smoke test for the JAX proof-of-concept backend.

Verifies that ``JaxBackend`` conforms to the ``Backend`` ABC and can
execute the two ops required by a DP DropUnit (quiesce + rebuild_groups)
against an 8-device virtual CPU mesh. If jax is not installed in the
test environment, the test is skipped.
"""

from __future__ import annotations

import os
import pytest

# Force 8 virtual CPU devices before any jax import.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

jax = pytest.importorskip("jax")
import numpy as np  # noqa: E402
from jax.sharding import Mesh  # noqa: E402

from fluidft.backend.base import Backend, BackendOp  # noqa: E402
from fluidft.backend.jax import JaxBackend  # noqa: E402


def test_jax_backend_is_conforming():
    """JaxBackend must implement the Backend ABC."""
    b = JaxBackend()
    assert isinstance(b, Backend)


def test_jax_backend_drop_unit_path():
    """The DropUnit op sequence (quiesce + rebuild_groups) runs end-to-end
    on an 8-device virtual CPU mesh."""
    devices = jax.devices()[:8]
    assert len(devices) == 8, (
        f"expected 8 CPU devices, got {len(devices)}; "
        'run with XLA_FLAGS="--xla_force_host_platform_device_count=8"'
    )

    mesh = Mesh(np.array(devices, dtype=object).reshape((8,)), ("dp",))
    b = JaxBackend()
    b.bind_mesh(mesh, state={"w": jax.numpy.zeros((4, 4))})

    # Simulate DropUnit: drop rank 3, survivors are 0,1,2,4,5,6,7.
    b.quiesce()
    survivors = [d.id for d in devices if d.id != 3]
    b.rebuild_groups({
        "survivors": survivors,
        "axis_name": "dp",
        "axis_size": 7,
    })

    op_names = [name for name, _ in b.op_log]
    assert op_names == ["quiesce", "rebuild_groups"]
    assert len(b.devices) == 7
    assert b.mesh.shape == {"dp": 7}


def test_jax_backend_cost_hint_is_conservative():
    """Every documented op has a positive cost estimate."""
    b = JaxBackend()
    for op_name in [
        "quiesce",
        "rebuild_groups",
        "redistribute",
        "migrate_opt",
        "broadcast_state",
        "save_checkpoint",
        "load_checkpoint",
    ]:
        op = BackendOp(name=op_name, kwargs={})
        hint = b.cost_hint(op, state=None)
        assert hint > 0, f"cost_hint for {op_name} should be positive, got {hint}"


if __name__ == "__main__":
    test_jax_backend_is_conforming()
    test_jax_backend_drop_unit_path()
    test_jax_backend_cost_hint_is_conservative()
    print("OK: JAX backend conformance smoke")
