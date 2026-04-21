"""weighted_allreduce_hook — DDP comm hook for non-uniform aggregation.

Per grammar §2.4 the omega aggregation rule is:

    bar_g = sum_i omega_i * g_i / sum_i omega_i

When all omega_i = 1, this is the standard mean. The hook is the mechanism for
implementing Rebalance (each device contributes proportional to its alpha) and
single-shot Bypass (omega = 0 for the bypassed device for one step).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    pass

log = logging.getLogger("fluidft.ddp_hook")


def weighted_allreduce_hook(
    process_group,
    omega: dict[int, float],
    *,
    one_shot: bool = False,
) -> Callable:
    """Build a DDP comm hook for `process_group` with per-rank weights `omega`.

    The hook is closed over a mutable reference to omega so callers can update
    weights between steps without re-registering. If `one_shot` is True, after
    one invocation the hook resets all weights to 1.0 (used by Bypass).

    Returns a callable suitable for `DDP.register_comm_hook(state=None, hook=...)`.
    """
    import torch
    import torch.distributed as dist

    # Normalize omega to dense per-rank vector.
    world = process_group.size()
    weights_state = {"omega": dict(omega), "one_shot_done": False}

    def _hook(state, bucket):
        # bucket.buffer() is a flat tensor of all-reduce input.
        buf = bucket.buffer()
        # Build the per-rank weight tensor on the right device.
        w = torch.tensor(
            [weights_state["omega"].get(r, 1.0) for r in range(world)],
            dtype=buf.dtype,
            device=buf.device,
        )
        my_rank = dist.get_rank(group=process_group)
        my_w = float(w[my_rank].item())
        # Step 1: scale local gradient by my omega, then all-reduce sum.
        buf.mul_(my_w)
        fut = dist.all_reduce(
            buf, op=dist.ReduceOp.SUM, group=process_group, async_op=True
        ).get_future()

        total = float(w.sum().item())
        if total <= 0:
            # Pathological case (all bypassed). Avoid div-by-zero by pretending
            # uniform aggregation. We log and keep training going.
            log.warning("weighted_allreduce: total omega <= 0; using uniform")
            total = float(world)

        def _finalize(f):
            tensor = f.value()[0]
            tensor.div_(total)
            if one_shot and not weights_state["one_shot_done"]:
                weights_state["omega"] = {r: 1.0 for r in range(world)}
                weights_state["one_shot_done"] = True
            return tensor

        return fut.then(_finalize)

    # Stash a setter so callers can update omega without re-registering.
    _hook.set_omega = lambda new_omega: weights_state.__setitem__("omega", dict(new_omega))  # type: ignore[attr-defined]
    return _hook


__all__ = ["weighted_allreduce_hook"]
