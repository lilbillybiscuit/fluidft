"""AdamW state migration (grammar §5.3)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Optional

if TYPE_CHECKING:
    pass

log = logging.getLogger("fluidft.optimizer")

OptRule = Literal["reshard", "reset", "rescale"]


@dataclass
class AdamWState:
    """Per-parameter AdamW state (grammar Definition 2.7).

    `m`, `v` are tensors (DTensor when on a mesh, plain Tensor otherwise).
    `step` is a scalar counter (per-parameter, since FSDP can have different
    steps per shard during recovery transients).

    Co-location with the parameter is enforced externally by C4.
    """

    m: object  # DTensor or torch.Tensor
    v: object
    step: int = 0


def migrate_opt(
    opt_state: AdamWState,
    target_mesh,
    target_placements,
    rule: OptRule = "reshard",
    *,
    omega_old: Optional[dict] = None,
    omega_new: Optional[dict] = None,
) -> AdamWState:
    """Migrate (m, v) to a new (mesh, placements) under the chosen rule.

    Rule A (reshard): redistribute m and v to the target. Default; gives the
      smallest Δ₀ and therefore the tightest Theorem 5.2 deviation bound.
      Uses the patched cross-mesh redistribute when available.

    Rule B (reset): allocate fresh m=0, v=0 of the target shape/placement.
      Δ₀ = ||v_{t₀}|| (large) but cheap to execute. Useful as a safe last
      resort when reshard is blocked (e.g. Sharded grow into a brand new
      partition that has no prior shard data).

    Rule C (rescale): Reshard m and v, then multiply v by the scalar
      `rescale_factor(omega_old, omega_new)` derived in grammar §5.3 to
      compensate for the change in effective per-step batch size when
      worker weights change (Rebalance / Bypass). Requires the per-device
      omega dicts to be provided.
    """
    if rule == "reset":
        return _reset(opt_state, target_mesh, target_placements)
    if rule == "reshard":
        return _reshard(opt_state, target_mesh, target_placements)
    if rule == "rescale":
        return _rescale(
            opt_state, target_mesh, target_placements,
            omega_old=omega_old, omega_new=omega_new,
        )
    raise ValueError(f"unknown opt_rule: {rule!r}")


def _reset(opt_state: AdamWState, target_mesh, target_placements) -> AdamWState:
    try:
        import torch
        from torch.distributed.tensor import DTensor, distribute_tensor
    except ImportError:  # pragma: no cover
        return AdamWState(m=opt_state.m, v=opt_state.v, step=opt_state.step)

    if isinstance(opt_state.m, DTensor):
        shape = opt_state.m.shape
        dtype = opt_state.m.dtype
    else:
        shape = opt_state.m.shape
        dtype = opt_state.m.dtype
    zeros = torch.zeros(shape, dtype=dtype, device="cuda")
    new_m = distribute_tensor(zeros, target_mesh, target_placements)
    new_v = distribute_tensor(zeros.clone(), target_mesh, target_placements)
    return AdamWState(m=new_m, v=new_v, step=opt_state.step)


def _reshard(opt_state: AdamWState, target_mesh, target_placements) -> AdamWState:
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:  # pragma: no cover
        return AdamWState(m=opt_state.m, v=opt_state.v, step=opt_state.step)

    if not isinstance(opt_state.m, DTensor):
        # Local tensor: nothing to migrate.
        return AdamWState(m=opt_state.m, v=opt_state.v, step=opt_state.step)
    new_m = _safe_redistribute(opt_state.m, target_mesh, target_placements)
    new_v = _safe_redistribute(opt_state.v, target_mesh, target_placements)
    return AdamWState(m=new_m, v=new_v, step=opt_state.step)


def _rescale(
    opt_state: AdamWState,
    target_mesh,
    target_placements,
    *,
    omega_old=None,
    omega_new=None,
) -> AdamWState:
    """Reshard, then multiply v by `rescale_factor(omega_old, omega_new)`.

    Per grammar §5.3 Rule C:
        v' = v * (Sw_old / Sw_new), where Sw = sum_i w_i^2 / (sum_i w_i)^2

    `Sw` is the per-step variance accumulator's effective sample-size factor;
    when worker weights change (Rebalance, Bypass), Sw shifts too, and v's
    EMA needs the inverse correction to stay an unbiased estimator of the
    new gradient distribution's second moment. m is unchanged.
    """
    new = _reshard(opt_state, target_mesh, target_placements)
    if omega_old is None or omega_new is None:
        log.warning(
            "rescale: omega_old/omega_new not provided -- skipping correction "
            "(behavior reduces to reshard)."
        )
        return new
    factor = rescale_factor(omega_old, omega_new)
    if factor != 1.0:
        try:
            from torch.distributed.tensor import DTensor

            v = new.v
            if isinstance(v, DTensor):
                # Multiply each local shard in-place; placement is preserved.
                v.to_local().mul_(factor)
            else:
                v.mul_(factor)
        except ImportError:
            pass
    return new


def rescale_factor(omega_old, omega_new) -> float:
    """Compute the §5.3 Rule C correction factor for AdamW v.

    Given per-device weight dicts {device_id: w}, returns
        (Σ ω² / (Σ ω)²)_old  /  (Σ ω² / (Σ ω)²)_new

    Both inputs must be non-empty and have at least one non-zero weight.
    """
    if isinstance(omega_old, dict):
        old_w = list(omega_old.values())
    else:
        old_w = list(omega_old)
    if isinstance(omega_new, dict):
        new_w = list(omega_new.values())
    else:
        new_w = list(omega_new)
    if not old_w or not new_w:
        raise ValueError("omega_old and omega_new must be non-empty")
    s_old_2 = sum(w * w for w in old_w)
    s_old_1 = sum(old_w)
    s_new_2 = sum(w * w for w in new_w)
    s_new_1 = sum(new_w)
    if s_old_1 == 0 or s_new_1 == 0:
        raise ValueError("omega sums must be non-zero")
    sw_old = s_old_2 / (s_old_1 * s_old_1)
    sw_new = s_new_2 / (s_new_1 * s_new_1)
    if sw_new == 0:
        raise ValueError("new omega gives zero effective sample-size factor")
    return sw_old / sw_new


def _safe_redistribute(dtensor, target_mesh, target_placements):
    """Redistribute via the patched DTensor.redistribute or fall back."""
    try:
        return dtensor.redistribute(target_mesh, target_placements)
    except NotImplementedError:
        from fluidft.backend.torch.ops import _redistribute_across_mesh_fallback

        return _redistribute_across_mesh_fallback(dtensor, target_mesh, target_placements)


# -----------------------------------------------------------------------------
# AdamW deviation bound (grammar Theorem 5.2) — analytical helpers for tests.
# -----------------------------------------------------------------------------


def adamw_deviation_bound(
    delta_0: float,
    beta_2: float,
    steps_since_transition: int,
) -> float:
    """||v_actual - v_ideal|| <= delta_0 * beta_2^t.

    Used by the benchmark to verify empirical deviation stays under the bound.
    """
    return delta_0 * (beta_2 ** steps_since_transition)


__all__ = [
    "AdamWState",
    "migrate_opt",
    "rescale_factor",
    "adamw_deviation_bound",
    "OptRule",
]
