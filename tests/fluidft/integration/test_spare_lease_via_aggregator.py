"""Integration test for the spare-rank lifecycle via the substrate aggregator.

Item 2 of the FluidFT plan unifies the spare lifecycle with the substrate's
per-rank command stream. This test exercises the path end-to-end:

  aggregator.event({"kind": "lease_spare", target_ranks=[3]})
  -> aggregator._enqueue_command_locked  (target-filtered)
  -> control_plane.commands_after(seq)
  -> spare.wait_for_lease(rank=3) returns a populated SpareLease

It also asserts the negative case: a non-target rank's `wait_for_lease` does
not pick up the lease record (the substrate filtered it out).
"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from fluidft.backend.pytorch.spare import SpareLease, wait_for_lease
from fluidft.runtime.aggregator import BootstrapAggregator


class _DirectAggregatorPlane:
    """Minimal control-plane shim that talks to a `BootstrapAggregator` directly.

    `LocalAgentControlPlane` is a Unix-socket HTTP client; building one in a
    pytest run requires spinning up a `RankControlAgent` subprocess (or
    in-process server). The contract `wait_for_lease` actually consumes is
    `commands_after(seq) -> list[dict]`, so we expose exactly that. This is
    the same interface the rank agent's Unix socket forwards over HTTP.
    """

    def __init__(self, aggregator: BootstrapAggregator, *, run_id: str, rank: int) -> None:
        self._aggregator = aggregator
        self._run_id = str(run_id)
        self._rank = int(rank)
        self.enabled = True

    def commands_after(self, seq: int) -> list[dict[str, Any]]:
        return self._aggregator.commands_after(self._run_id, str(self._rank), int(seq))


def test_spare_wait_for_lease_resolves_via_aggregator_command_stream() -> None:
    aggregator = BootstrapAggregator()
    run_id = "spare-lease-test"

    # Pre-register the target rank so it appears in `run.ranks`. The
    # aggregator's targeted enqueue path doesn't require this, but it mirrors
    # the realistic flow where every rank (spare or active) has joined.
    aggregator.join({"run_id": run_id, "rank": 3, "world_size": 4})
    aggregator.join({"run_id": run_id, "rank": 5, "world_size": 4})

    target_plane = _DirectAggregatorPlane(aggregator, run_id=run_id, rank=3)
    other_plane = _DirectAggregatorPlane(aggregator, run_id=run_id, rank=5)

    lease_holder: dict[str, SpareLease] = {}

    def _consume() -> None:
        lease_holder["target"] = wait_for_lease(
            rank=3,
            poll_interval_s=0.05,
            timeout_s=2.0,
            control_plane=target_plane,
        )

    waiter = threading.Thread(target=_consume, daemon=True)
    started_at = time.time()
    waiter.start()

    # Drive the lease event after a tiny pause so the waiter is genuinely
    # blocked in `commands_after` when the command is enqueued.
    time.sleep(0.05)
    aggregator.event(
        {
            "run_id": run_id,
            "rank": 0,
            "kind": "lease_spare",
            "spare_ranks": [3],
            "target_ranks": [3],
            "replica_id": "replica-A",
            "replaces_rank": 1,
            "metadata": {"reason": "test"},
        }
    )

    waiter.join(timeout=2.5)
    elapsed = time.time() - started_at
    assert not waiter.is_alive(), "wait_for_lease did not return within deadline"
    assert "target" in lease_holder, "wait_for_lease produced no SpareLease"

    lease = lease_holder["target"]
    assert lease.rank == 3
    assert lease.leased is True
    assert lease.replica_id == "replica-A"
    assert lease.replaces_rank == 1
    assert lease.metadata == {"reason": "test"}
    # The waker fires within poll_interval_s (50 ms) plus aggregator overhead.
    # Allow a generous 750 ms ceiling so this isn't flaky on slow CI.
    assert elapsed < 0.75, f"lease took too long to wake: {elapsed:.3f}s"

    # Non-target rank should NOT receive the lease command — its queue is
    # filtered out by `_enqueue_command_locked` when target_ranks=[3].
    other_records = other_plane.commands_after(0)
    assert all(
        r.get("kind") != "lease_spare" for r in other_records
    ), f"non-target rank received lease_spare unexpectedly: {other_records}"


def test_spare_wait_for_lease_times_out_for_non_target_rank() -> None:
    aggregator = BootstrapAggregator()
    run_id = "spare-lease-nontarget"
    aggregator.join({"run_id": run_id, "rank": 3, "world_size": 4})
    aggregator.join({"run_id": run_id, "rank": 5, "world_size": 4})

    aggregator.event(
        {
            "run_id": run_id,
            "rank": 0,
            "kind": "lease_spare",
            "spare_ranks": [3],
            "target_ranks": [3],
            "replica_id": "replica-B",
            "replaces_rank": 2,
        }
    )

    # Rank 5 was not in `target_ranks`, so its command queue is empty for the
    # `lease_spare` kind. wait_for_lease must time out and return leased=False.
    other_plane = _DirectAggregatorPlane(aggregator, run_id=run_id, rank=5)

    started = time.time()
    lease = wait_for_lease(
        rank=5,
        poll_interval_s=0.02,
        timeout_s=0.25,
        control_plane=other_plane,
    )
    elapsed = time.time() - started
    assert lease == SpareLease(rank=5, leased=False)
    # Timeout should have actually elapsed; we didn't return early.
    assert elapsed >= 0.2, f"non-target wait returned too soon: {elapsed:.3f}s"


def test_spare_wait_for_lease_dormant_when_no_control_plane() -> None:
    """When no control plane is attached, fall back to the dormant-spin path
    the legacy implementation used when FLUID_COORDINATOR_URL was unset."""
    started = time.time()
    lease = wait_for_lease(rank=7, timeout_s=0.1, control_plane=None)
    elapsed = time.time() - started
    assert lease == SpareLease(rank=7, leased=False)
    assert elapsed >= 0.08, f"dormant fallback returned too quickly: {elapsed:.3f}s"


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__, "-x", "-v"])
