"""Sanity tests for fluidft.backend.torch.pg_cache (no-torch path)."""
from __future__ import annotations

import pytest

from fluidft.backend.torch.pg_cache import PgCache


def test_get_unbuilt_raises():
    cache = PgCache(world_size=4)
    with pytest.raises(KeyError):
        cache.get_dp_leave_one_out(victim=0)


def test_has_negative_before_build():
    cache = PgCache(world_size=4)
    for v in range(4):
        assert not cache.has_dp_leave_one_out(v)


def test_precompute_no_dist_returns_zero(monkeypatch):
    """Without an initialized PG, precompute should no-op gracefully."""
    cache = PgCache(world_size=4)
    dt = cache.precompute_dp_leave_one_out()
    assert dt == 0.0
    for v in range(4):
        assert not cache.has_dp_leave_one_out(v)
