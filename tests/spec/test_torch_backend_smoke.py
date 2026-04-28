"""
Conformance smoke test for the PyTorch reference backend.

Verifies that ``PyTorchBackend`` conforms to the ``Backend`` ABC, and
that every op records into ``op_log`` as the Backend contract requires.
The actual NCCL collectives are exercised by the GPU examples under
``examples/pytorch/`` (which require a multi-GPU machine); this test is
the single-process CPU-friendly contract check.

If torch is not installed in the test environment, the test is skipped.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from fluidft.backend.base import Backend, BackendOp  # noqa: E402
from fluidft.backend.torch import PyTorchBackend  # noqa: E402
from fluidft.compute.objects import (  # noqa: E402
    Axis, Device, Layout, TensorMeta, TypedDeviceMesh,
)
from fluidft.compute.axes import Replicated  # noqa: E402
from fluidft.compute.state import OptimizerStateMeta, TrainingState  # noqa: E402


def test_pytorch_backend_is_conforming():
    """PyTorchBackend must implement the Backend ABC."""
    b = PyTorchBackend()
    assert isinstance(b, Backend)


def test_pytorch_backend_recording_ops():
    """Every ABC method records into op_log."""
    b = PyTorchBackend()
    tensor = TensorMeta(fqn="w", shape=(16, 16), dtype="float32", role="parameter")

    b.redistribute(tensor, "Shard(0)", "Shard(1)")
    b.migrate_opt(tensor, "reshard")
    b.broadcast_state(tensor, src_rank=0, dst_ranks=[1, 2])
    b.save_checkpoint("/tmp/not-real-path")

    # Just verify the recording, not that the underlying torch ops ran
    # (we don't have a process group in this test).
    op_names = [n for n, _ in b.op_log]
    assert op_names == ["redistribute", "migrate_opt", "broadcast_state", "save_checkpoint"]


def test_pytorch_backend_cost_hint_is_conservative():
    """Every op has a positive floor cost; byte-weighted ops add
    bytes/bandwidth on top."""
    b = PyTorchBackend(bw_gbps=10.0)
    zero = BackendOp(name="quiesce", kwargs={})
    heavy = BackendOp(name="redistribute", kwargs={"bytes": 10 * 10**9})  # 10GB
    assert b.cost_hint(zero, state=None) > 0
    # 10GB / 10GB/s = 1s, plus the floor.
    assert b.cost_hint(heavy, state=None) >= 1.0


def test_pytorch_backend_with_validity():
    """End-to-end: validate a TrainingState, then have the backend record
    the ops a plan would issue. Exercises the compute↔backend boundary
    without requiring a process group."""
    devices = [
        Device(id=i, type="cuda", mem=16 * 1024**3, flops=4e13, node_id=0)
        for i in range(4)
    ]
    mesh = TypedDeviceMesh(
        devices=list(devices),
        axes=[Axis(name="dp", size=4, type=Replicated())],
    )
    tensors = [
        TensorMeta(fqn="block0.w", shape=(64, 128), dtype="float32", role="parameter"),
        TensorMeta(fqn="block0.b", shape=(128,), dtype="float32", role="parameter"),
    ]
    state = TrainingState(
        devices=devices, mesh=mesh, tensors=tensors,
        layout=Layout(mesh=mesh, pi={}),
        optimizer_state={t.fqn: OptimizerStateMeta(fqn=t.fqn) for t in tensors},
    )
    from fluidft.compute.state import validate
    assert validate(state).ok

    b = PyTorchBackend()
    # Pretend we just planned a DropUnit on DP.
    b.quiesce(group=None)
    assert b.op_log[-1][0] == "quiesce"


if __name__ == "__main__":
    test_pytorch_backend_is_conforming()
    test_pytorch_backend_recording_ops()
    test_pytorch_backend_cost_hint_is_conservative()
    test_pytorch_backend_with_validity()
    print("OK: PyTorch backend conformance smoke")
