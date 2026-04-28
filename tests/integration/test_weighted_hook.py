"""Integration test for fluidft.backend.torch.ddp_hook.weighted_allreduce_hook.

Validates the omega aggregation rule of grammar §2.4:

    bar_g = (sum_i omega_i * g_i) / (sum_i omega_i)

across 4 gloo CPU ranks. We exercise three scenarios:

  1. Uniform weights (omega_i = 1 for all i) -> simple mean (standard DDP).
  2. Non-uniform weights -> weighted mean (Rebalance).
  3. omega_i = 0 for one rank -> that rank's gradient is dropped (Bypass / DropUnit
     equivalent in the aggregation phase).

We simulate a DDP bucket manually rather than wiring real torch.nn.parallel.DDP,
because the hook only needs `bucket.buffer()` and a ProcessGroup; this keeps
the test fast and free of CUDA dependency.
"""

from __future__ import annotations

import os
import socket
import time
from multiprocessing import Process, Queue

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class _FakeBucket:
    """Stand-in for torch.nn.parallel.DistributedDataParallel's GradBucket.

    The hook only reads `.buffer()` and writes back into the returned tensor.
    """

    def __init__(self, buf):
        self._buf = buf

    def buffer(self):
        return self._buf


def _run_one_scenario(rank: int, world_size: int, port: int, omega_vec, q: Queue,
                      one_shot: bool):
    """Each rank: build a per-rank gradient, call the hook, verify the result."""
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        dist.init_process_group(backend="gloo")

        from fluidft.backend.torch.ddp_hook import weighted_allreduce_hook

        # Each rank's "gradient" is a constant vector equal to its rank.
        # Truth: bar_g = sum(omega_i * i) / sum(omega_i)
        local_g = torch.full((4,), float(rank), dtype=torch.float32)
        bucket = _FakeBucket(local_g.clone())

        omega = {r: float(w) for r, w in enumerate(omega_vec)}
        hook = weighted_allreduce_hook(dist.group.WORLD, omega, one_shot=one_shot)

        # Invoke twice to test the one_shot reset. Each call returns a
        # future chained off all_reduce; we must `.wait()` before reading.
        first_fut = hook(state=None, bucket=bucket)
        first_fut.wait()
        first = first_fut.value()
        if isinstance(first, list):
            first = first[0]

        bucket2 = _FakeBucket(local_g.clone())
        second_fut = hook(state=None, bucket=bucket2)
        second_fut.wait()
        second = second_fut.value()
        if isinstance(second, list):
            second = second[0]

        q.put((rank, first.tolist(), second.tolist()))
    except Exception:
        import traceback

        q.put((rank, "err", traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _spawn(world_size: int, omega_vec, one_shot: bool):
    port = _free_port()
    q = Queue()
    procs = [
        Process(target=_run_one_scenario,
                args=(r, world_size, port, omega_vec, q, one_shot))
        for r in range(world_size)
    ]
    for p in procs:
        p.start()
    deadline = time.time() + 60
    for p in procs:
        remaining = max(0.1, deadline - time.time())
        p.join(timeout=remaining)
    for p in procs:
        if p.is_alive():
            p.terminate()
            p.join(timeout=2)
    results = []
    while not q.empty():
        results.append(q.get())
    exit_codes = [p.exitcode for p in procs]
    # Surface any worker-side exception so test failures are diagnosable.
    for r in results:
        if len(r) >= 3 and r[1] == "err":
            raise RuntimeError(f"worker rank {r[0]} failed:\n{r[2]}")
    return results, exit_codes


def _expected_weighted_mean(world_size: int, omega):
    total = sum(omega)
    if total <= 0:
        # Hook treats this as uniform fallback.
        return sum(range(world_size)) / world_size
    return sum(o * i for i, o in enumerate(omega)) / total


def test_uniform_weights_match_standard_mean():
    """omega = (1, 1, 1, 1) -> mean(0,1,2,3) = 1.5"""
    omega = [1.0, 1.0, 1.0, 1.0]
    results, exits = _spawn(4, omega, one_shot=False)
    assert all(c == 0 for c in exits), f"exits: {exits}"
    expected = _expected_weighted_mean(4, omega)
    for rank, first, _second in results:
        assert all(abs(v - expected) < 1e-5 for v in first), \
            f"rank {rank}: got {first}, expected {expected}"


def test_nonuniform_weights_produce_weighted_mean():
    """omega = (2, 1, 1, 0.5) -> weighted_mean(g) = (2*0+1*1+1*2+0.5*3)/4.5 = 4.5/4.5 = 1.0"""
    omega = [2.0, 1.0, 1.0, 0.5]
    results, exits = _spawn(4, omega, one_shot=False)
    assert all(c == 0 for c in exits), f"exits: {exits}"
    expected = _expected_weighted_mean(4, omega)
    assert abs(expected - 1.0) < 1e-9, "test math sanity"
    for rank, first, _second in results:
        assert all(abs(v - expected) < 1e-5 for v in first), \
            f"rank {rank}: got {first}, expected {expected}"


def test_zero_omega_drops_that_ranks_contribution():
    """omega = (1, 0, 1, 1) -> rank 1's gradient is zeroed; mean = (0+2+3)/3 = 5/3"""
    omega = [1.0, 0.0, 1.0, 1.0]
    results, exits = _spawn(4, omega, one_shot=False)
    assert all(c == 0 for c in exits), f"exits: {exits}"
    expected = _expected_weighted_mean(4, omega)
    assert abs(expected - 5.0 / 3.0) < 1e-9, "test math sanity"
    for rank, first, _second in results:
        assert all(abs(v - expected) < 1e-5 for v in first), \
            f"rank {rank}: got {first}, expected {expected}"


def test_one_shot_resets_after_first_call():
    """one_shot=True: first call uses omega; second call uses uniform."""
    omega = [1.0, 0.0, 1.0, 1.0]
    results, exits = _spawn(4, omega, one_shot=True)
    assert all(c == 0 for c in exits), f"exits: {exits}"
    first_expected = _expected_weighted_mean(4, omega)
    second_expected = sum(range(4)) / 4  # uniform mean
    for rank, first, second in results:
        assert all(abs(v - first_expected) < 1e-5 for v in first), \
            f"rank {rank} first: got {first}, expected {first_expected}"
        assert all(abs(v - second_expected) < 1e-5 for v in second), \
            f"rank {rank} second: got {second}, expected {second_expected}"
