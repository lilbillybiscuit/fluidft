"""Unit tests for fluidft.compute.optimizer (grammar §5.3, Theorem 5.2).

Covers:
  - rescale_factor: closed-form against worked examples
  - migrate_opt rule dispatch (rule names map to the right code paths)
  - Empirical AdamW Theorem 5.2: simulate v's two trajectories and verify
    ||v_actual - v_ideal|| <= delta_0 * beta_2^t on a synthetic gradient stream.

No GPU / no torch.distributed needed; tensors are local.
"""

from __future__ import annotations

import math

import pytest
import torch

from fluidft.compute.optimizer import (
    AdamWState,
    adamw_deviation_bound,
    migrate_opt,
    rescale_factor,
)


# ---------------------------------------------------------------------------
# rescale_factor closed-form
# ---------------------------------------------------------------------------


class TestRescaleFactor:
    def test_uniform_to_uniform_is_one(self):
        old = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}
        new = {0: 1.0, 1: 1.0, 2: 1.0}
        # Sw_old = 4 / 16 = 0.25; Sw_new = 3 / 9 = 1/3. Factor = 0.25 / (1/3) = 0.75
        assert rescale_factor(old, new) == pytest.approx(0.75)

    def test_drop_one_uniform_worker(self):
        old = [1.0, 1.0, 1.0, 1.0]
        new = [1.0, 1.0, 1.0]
        # Same as above.
        assert rescale_factor(old, new) == pytest.approx(0.75)

    def test_bypass_one_step_zero_weight(self):
        """Bypass: one device gets omega=0 for one step. v should be rescaled
        by Sw_old / Sw_new where the new effective N is 3 instead of 4."""
        old = [1.0, 1.0, 1.0, 1.0]
        new = [1.0, 1.0, 1.0, 0.0]
        # Sw_old = 4/16 = 0.25
        # Sw_new = 3 / 9 = 1/3 (the zero contributes nothing)
        assert rescale_factor(old, new) == pytest.approx(0.75)

    def test_rebalance_partial_weight(self):
        """Rebalance: one device degraded to 0.5 weight."""
        old = [1.0, 1.0, 1.0, 1.0]
        new = [1.0, 1.0, 1.0, 0.5]
        # Sw_old = 4/16 = 0.25
        # Sw_new = (3 + 0.25) / (3.5)^2 = 3.25 / 12.25
        expected = 0.25 / (3.25 / 12.25)
        assert rescale_factor(old, new) == pytest.approx(expected)

    def test_grow_one_uniform_worker(self):
        old = [1.0, 1.0, 1.0]
        new = [1.0, 1.0, 1.0, 1.0]
        # Inverse of drop_one_uniform: 4/3
        assert rescale_factor(old, new) == pytest.approx(4 / 3)

    def test_rejects_empty(self):
        with pytest.raises(ValueError):
            rescale_factor([], [1.0])
        with pytest.raises(ValueError):
            rescale_factor([1.0], [])

    def test_rejects_zero_sum(self):
        with pytest.raises(ValueError):
            rescale_factor([0.0, 0.0], [1.0])


# ---------------------------------------------------------------------------
# migrate_opt rule dispatch (local-tensor path only -- no DTensor needed)
# ---------------------------------------------------------------------------


class TestMigrateOptDispatch:
    def test_unknown_rule_raises(self):
        st = AdamWState(m=torch.zeros(4), v=torch.zeros(4), step=10)
        with pytest.raises(ValueError, match="unknown opt_rule"):
            migrate_opt(st, target_mesh=None, target_placements=None, rule="nonsense")

    def test_reshard_local_passthrough(self):
        """For a non-DTensor input, reshard returns the same tensors and
        preserves step. The DTensor path is exercised in p3-tp-e2e."""
        m = torch.randn(8)
        v = torch.randn(8).abs()
        st = AdamWState(m=m, v=v, step=42)
        out = migrate_opt(st, target_mesh=None, target_placements=None, rule="reshard")
        assert out.m is m
        assert out.v is v
        assert out.step == 42

    def test_rescale_without_omegas_falls_back_to_reshard(self):
        """If caller forgets the omegas, log warning and behave like reshard."""
        m = torch.randn(8)
        v = torch.randn(8).abs()
        st = AdamWState(m=m, v=v, step=42)
        out = migrate_opt(st, target_mesh=None, target_placements=None, rule="rescale")
        assert out.m is m
        assert out.v is v


# ---------------------------------------------------------------------------
# Theorem 5.2: empirical deviation bound for AdamW v under reshard
# ---------------------------------------------------------------------------


def _adamw_step(v: torch.Tensor, g: torch.Tensor, beta_2: float) -> torch.Tensor:
    """Single AdamW v-update: v <- beta2 * v + (1 - beta2) * g**2."""
    return beta_2 * v + (1.0 - beta_2) * g.pow(2)


class TestTheorem5_2:
    def test_deviation_decays_under_bound(self):
        """Simulate two v-trajectories that diverge at t0 by delta_0, then
        receive identical gradients. Verify ||v_actual - v_ideal||_2 stays
        under the analytical bound delta_0 * beta_2^t for many steps."""
        torch.manual_seed(0)
        beta_2 = 0.999
        n = 256

        v_ideal = torch.randn(n).abs() * 1e-3 + 1e-4
        # Inject a perturbation to model the transition's reshard error.
        delta_init = torch.randn(n) * 1e-5
        v_actual = v_ideal + delta_init

        delta_0 = float(delta_init.norm().item())

        # Evolve both trajectories with the same gradient stream.
        T = 5000
        gradients = torch.randn(T, n) * 0.01

        max_violation = 0.0
        for t in range(1, T + 1):
            g = gradients[t - 1]
            v_ideal = _adamw_step(v_ideal, g, beta_2)
            v_actual = _adamw_step(v_actual, g, beta_2)
            actual_dev = float((v_actual - v_ideal).norm().item())
            bound = adamw_deviation_bound(delta_0, beta_2, t)
            # Allow numerical slack for fp32 roundoff. The bound is exact in
            # exact arithmetic; fp32 introduces ~O(eps * t * delta) drift.
            slack = bound + 1e-8
            if actual_dev > slack:
                max_violation = max(max_violation, actual_dev - slack)
        assert max_violation == 0.0, (
            f"Theorem 5.2 violated by {max_violation} (would-be max delta dev)"
        )

    def test_bound_halves_every_693_steps(self):
        """Sanity check on the analytical helper: with beta_2 = 0.999, the
        deviation bound should halve every ~693 steps (per grammar §5)."""
        beta_2 = 0.999
        delta_0 = 1.0
        # ln(2) / ln(1/beta_2) = 0.693 / 0.001 = 693
        half_life = math.log(2) / -math.log(beta_2)
        assert 690 < half_life < 695
        b1 = adamw_deviation_bound(delta_0, beta_2, 1)
        b693 = adamw_deviation_bound(delta_0, beta_2, 693)
        # Should be very close to 0.5
        assert 0.49 < b693 < 0.51
        assert b1 > b693
