"""Integration test for fluidft.SparePoolLauncher.

Spawns N_MAX=4 gloo workers. Initially 2 are active. The supervisor
then issues:
  1. JoinRequest -> rank 2 activates (active = {0, 1, 2})
  2. JoinRequest -> rank 3 activates (active = {0, 1, 2, 3})
  3. DropRequest(target=0) -> rank 0 demoted to spare (active = {1, 2, 3})
  4. StopRequest

Each worker reports its arbiter's view of `active_ranks` after every
control-message round. We verify all workers agree on the membership at
every step.
"""
from __future__ import annotations

import pytest

import fluidft as flft
from fluidft.backend.torch.launcher import StopRequest


def _arbiter_worker(ctx) -> None:
    import torch.distributed as dist

    dist.init_process_group(backend="gloo")
    arbiter = ctx.activate_arbiter(backend="gloo")
    history = [(arbiter.active_ranks[:], arbiter.am_active)]

    while True:
        msg = ctx.poll_control(timeout=10.0)
        if msg is None:
            break
        if isinstance(msg, StopRequest):
            arbiter.process_control(msg)
            break
        arbiter.process_control(msg)
        history.append((arbiter.active_ranks[:], arbiter.am_active))

    ctx.report({"ok": True, "history": history})
    dist.destroy_process_group()


def test_spare_pool_join_drop_lifecycle():
    sup = flft.SparePoolLauncher(
        worker_fn=_arbiter_worker,
        n_max=4,
        n_initial_active=2,
        backend="gloo",
    )
    sup.start()
    sup.request_join()                  # -> active = {0, 1, 2}
    sup.request_join()                  # -> active = {0, 1, 2, 3}
    sup.request_drop(target_rank=0)     # -> active = {1, 2, 3}
    sup.request_stop()
    results = sup.wait(timeout=60)

    assert len(results) == 4, results
    failures = [r for r in results if not r.get("ok", False)]
    if failures:
        pytest.fail(f"workers errored: {failures}")

    by_rank = {r["rank"]: r for r in results}
    for rank in range(4):
        h = by_rank[rank]["history"]
        # 4 entries: initial + 3 control messages (stop reports too).
        assert len(h) == 4, (rank, h)
        # Initial: active = {0, 1}
        assert h[0][0] == [0, 1]
        # After 1st join: active = {0, 1, 2}
        assert h[1][0] == [0, 1, 2]
        # After 2nd join: active = {0, 1, 2, 3}
        assert h[2][0] == [0, 1, 2, 3]
        # After drop: active = {1, 2, 3}
        assert h[3][0] == [1, 2, 3]

    # am_active flags
    assert by_rank[0]["history"] == [
        ([0, 1], True), ([0, 1, 2], True),
        ([0, 1, 2, 3], True), ([1, 2, 3], False),
    ]
    assert by_rank[2]["history"] == [
        ([0, 1], False), ([0, 1, 2], True),
        ([0, 1, 2, 3], True), ([1, 2, 3], True),
    ]
    assert by_rank[3]["history"] == [
        ([0, 1], False), ([0, 1, 2], False),
        ([0, 1, 2, 3], True), ([1, 2, 3], True),
    ]
