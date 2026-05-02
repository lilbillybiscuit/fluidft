"""Unit tests for the calibrated cost model in `planner/cost.py`.

Verifies that the bandwidth-aware formulas produce the documented terms
and that the calibration constants stay grounded in the seam sweep
results (tests/fluidft_seam/results/RESULTS.md).
"""
from __future__ import annotations

import math

import pytest

from fluidft.planner import cost as _cost


# --- Calibration constants stay sane (RESULTS.md provenance) ---------------

def test_live_reshard_bandwidth_in_measured_range():
    """Median measured was ~30 GB/s; peak 108.5 GB/s. Default must sit in
    a sane order-of-magnitude (10-100 GB/s)."""
    assert 10e9 <= _cost.LIVE_RESHARD_BW_BPS <= 200e9


def test_checkpoint_bandwidth_an_order_below_live_reshard():
    """Disk-checkpoint must be at least 10x slower than live reshard
    (otherwise the planner has no reason to prefer live recovery)."""
    assert _cost.LIVE_RESHARD_BW_BPS / _cost.CHECKPOINT_BW_BPS >= 10


def test_rollback_full_strictly_above_rollback_none():
    assert _cost.ROLLBACK_FULL > _cost.ROLLBACK_NONE


# --- Bandwidth formulas ----------------------------------------------------

def test_reshard_time_for_zero_bytes_is_quiesce_only():
    assert _cost.reshard_time_s(0) == _cost.QUIESCE_S


def test_reshard_time_scales_linearly_with_bytes():
    t_1gb = _cost.reshard_time_s(1e9) - _cost.QUIESCE_S
    t_10gb = _cost.reshard_time_s(10e9) - _cost.QUIESCE_S
    # Linear scaling within a small tolerance.
    assert math.isclose(t_10gb / t_1gb, 10.0, rel_tol=1e-9)


def test_reshard_time_per_tensor_slower_than_batched():
    bytes_to_move = 5e9
    t_batched = _cost.reshard_time_s(bytes_to_move, batched=True)
    t_per_tensor = _cost.reshard_time_s(bytes_to_move, batched=False)
    assert t_per_tensor > t_batched


def test_checkpoint_time_slower_than_live_reshard():
    bytes_to_move = 5e9
    t_live = _cost.reshard_time_s(bytes_to_move)
    t_ckpt = _cost.checkpoint_restore_time_s(bytes_to_move)
    assert t_ckpt > t_live


# --- Recipe builders return the documented term shape ----------------------

def test_estimate_drop_unit_term_shape():
    terms = _cost.estimate_drop_unit(
        bytes_to_rebuild=1e9, failed_count=1, total_count=4
    )
    assert set(terms.keys()) == {"rollback", "recovery_time", "data_movement", "lost_capacity"}
    assert terms["rollback"] == _cost.ROLLBACK_NONE
    assert terms["lost_capacity"] == 0.25
    # data_movement is in GB, not bytes (see cost.py module docstring).
    assert math.isclose(terms["data_movement"], 1.0, rel_tol=1e-9)


def test_estimate_checkpoint_restore_marks_full_rollback():
    terms = _cost.estimate_checkpoint_restore(bytes_to_restore=2e9)
    assert terms["rollback"] == _cost.ROLLBACK_FULL
    assert math.isclose(terms["data_movement"], 2.0, rel_tol=1e-9)


def test_estimate_tp_reshard_live_same_shape_no_heterogeneity():
    terms = _cost.estimate_tp_reshard_live(
        bytes_to_move=1e9, failed_count=1, total_count=4, same_shape=True,
    )
    assert terms["heterogeneity"] == 0.0
    assert terms["rollback"] == _cost.ROLLBACK_NONE


def test_estimate_tp_reshard_live_reduced_shape_has_heterogeneity():
    terms = _cost.estimate_tp_reshard_live(
        bytes_to_move=1e9, failed_count=1, total_count=4, same_shape=False,
    )
    assert terms["heterogeneity"] == 1.0


def test_estimate_pp_migrate_includes_moves_count():
    terms = _cost.estimate_pp_migrate(
        bytes_to_move=1e9, moves_count=2, failed_count=1, total_count=4,
    )
    assert terms["moves"] == 2.0


def test_estimate_repartition_planning_only_marks_full_rollback_and_heterogeneity():
    """The FSDP/CP/EP fallback must declare both penalties so a real
    realization wins on cost when both are available."""
    terms = _cost.estimate_repartition_planning_only(bytes_to_restore=1e9)
    assert terms["rollback"] == _cost.ROLLBACK_FULL
    assert terms["heterogeneity"] == 1.0


# --- Calibration injection -------------------------------------------------

def test_custom_calibration_overrides_defaults():
    """Tests can pass a CostCalibration to inject specific constants and
    verify formula correctness independent of production tuning."""
    cal = _cost.CostCalibration(live_reshard_bw_bps=10e9, quiesce_s=0.0)
    # 1 GB at 10 GB/s = 0.1s, no quiesce.
    assert math.isclose(_cost.reshard_time_s(1e9, cal=cal), 0.1, rel_tol=1e-9)


# --- Live reshard beats checkpoint at the planner level --------------------

def test_live_reshard_strictly_cheaper_than_checkpoint_for_realistic_state():
    """Sanity: a 5 GB recovery should produce a dramatically lower
    score under live reshard than under checkpoint restore. This is
    the property the cost model must preserve for the planner to pick
    the right candidate."""
    bytes_to_move = 5e9
    live = _cost.estimate_tp_reshard_live(
        bytes_to_move=bytes_to_move, failed_count=1, total_count=4, same_shape=True,
    )
    ckpt = _cost.estimate_checkpoint_restore(bytes_to_restore=bytes_to_move)
    assert live["recovery_time"] < ckpt["recovery_time"]
    assert live["rollback"] < ckpt["rollback"]
