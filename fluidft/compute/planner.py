"""Planner: enumerate, filter, score, choose (grammar §7.1)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fluidft.compute.cost import cost
from fluidft.observe.events import (
    Degrade,
    Event,
    HealthOK,
    Join,
    Loss,
    NodeLoss,
    Preempt,
    affected_axes,
)

if TYPE_CHECKING:
    from fluidft.compute.policy import Policy
    from fluidft.compute.state import TrainingState

log = logging.getLogger("fluidft.planner")


@dataclass
class Planner:
    policy: "Policy"

    def plan(self, state: "TrainingState", event: Event):
        """Algorithm in grammar §7.1: enumerate, filter, score, pick.

        Returns a Transition or None if nothing is feasible.
        """
        # 1. Enumerate candidates appropriate for the event class.
        candidates = list(self._enumerate(state, event))
        log.info(f"planner: enumerated {len(candidates)} candidates for {event!r}")

        # 2. Filter by validity (grammar's `valid` function = inference rule premises).
        #    Then simulate the transition's apply() and re-check C1..C5 against
        #    the resulting state. A transition is accepted only if the post-
        #    transition state is still valid; this is the inductive invariant
        #    of the planner (grammar §7.1: "the chosen transition preserves
        #    C1..C5 by construction").
        from fluidft.compute.state import validate

        feasible = []
        for cand in candidates:
            if not cand.is_valid(state):
                log.debug(f"  reject (pre-cond invalid): {cand}")
                continue
            try:
                result = cand.apply(state)
            except (NotImplementedError, ValueError) as exc:
                log.debug(f"  reject (apply failed: {exc}): {cand}")
                continue
            new_state = result.new_state if result.new_state is not None else state
            post = validate(new_state)
            if not post.ok:
                log.debug(f"  reject (post-cond invalid: {post.reason()}): {cand}")
                continue
            feasible.append(cand)

        if not feasible:
            from fluidft.compute.transitions import CheckpointFallback

            if self.policy.allow_ckpt_fallback:
                fallback = CheckpointFallback()
                if fallback.is_valid(state):
                    log.info("planner: no in-memory plan; using CheckpointFallback")
                    return fallback
            return None

        # 3. Score by cost. Choose minimum.
        scored = [(cost(c, state).total(), c) for c in feasible]
        scored.sort(key=lambda x: x[0])
        chosen_cost, chosen = scored[0]
        log.info(
            f"planner: chose {chosen.__class__.__name__} (cost={chosen_cost*1000:.2f} ms) "
            f"out of {[c.__class__.__name__ for _, c in scored]}"
        )
        return chosen

    # -------------------------------------------------------------------------

    def _enumerate(self, state: "TrainingState", event: Event):
        """Yield candidate transitions for `event`. The grammar does not pin
        down a specific enumeration order; we use:

        - Loss / NodeLoss / Preempt: try Swap (if spare), then DropUnit, then
          Shrink, then CheckpointFallback.
        - Degrade: try Rebalance, Bypass (single-shot), DropUnit.
        - Join: try Grow.
        - HealthOK: nothing (omega reset is part of the next Rebalance).
        """
        from fluidft.compute.objects import DeviceState
        from fluidft.compute.transitions import (
            Bypass,
            DropUnit,
            Grow,
            Rebalance,
            RepartitionStage,
            Shrink,
            Swap,
        )

        if isinstance(event, (Loss, NodeLoss, Preempt)):
            devs = [event.device] if isinstance(event, (Loss, Preempt)) else event.devices
            spares = [d for d in state.devices if d.state is DeviceState.SPARE]
            for failed in devs:
                for spare in spares:
                    yield Swap(failed=failed, spare=spare)
            for d in devs:
                axes = affected_axes(event, state.mesh)
                for axis_name, position in axes.items():
                    axis = state.mesh.axis(axis_name)
                    from fluidft.compute.axes import Replicated, Staged

                    if isinstance(axis.type, Replicated) and axis.size >= 2:
                        yield DropUnit(axis_name=axis_name, axis_position=position)
                    if isinstance(axis.type, Staged) and axis.size >= 2:
                        yield RepartitionStage(
                            axis_name=axis_name,
                            failed_position=position,
                            state_source="dp_peer",
                        )
                        continue
                    if axis.size >= 2:
                        # Grammar Algorithm 1: enumerate Cohort always, and
                        # optionally Local/Scoped per axis policy. For each
                        # scope we emit a Shrink candidate; the planner's
                        # filter+score loop picks the cheapest feasible one.
                        for scope in self._scopes_for_axis(state, axis_name, axes):
                            yield Shrink(
                                axis_name=axis_name,
                                new_size=axis.size - 1,
                                scope=scope,
                            )
        elif isinstance(event, Degrade):
            d = event.device
            policy = self.policy.for_axis  # lookup helper
            axes = affected_axes(event, state.mesh)
            # Bypass and DropUnit only work along Replicated axes.
            from fluidft.compute.axes import Replicated

            for axis_name, position in axes.items():
                axis = state.mesh.axis(axis_name)
                ap = policy(axis_name)
                if event.alpha < ap.bypass_thr and isinstance(axis.type, Replicated):
                    yield Bypass(device=d)
                if event.alpha < ap.drop_thr and isinstance(axis.type, Replicated):
                    if axis.size >= 2:
                        yield DropUnit(axis_name=axis_name, axis_position=position)
            # Always offer Rebalance with omega = alpha for d.
            yield Rebalance(new_omega={d.id: event.alpha})
        elif isinstance(event, Join):
            d = event.device
            for axis in state.mesh.axes:
                # For Join we don't yet know which subgroup the new device
                # should join; enumerate Cohort (default) plus axis-policy
                # variants. position=0 is a placeholder — Local/Scoped grow
                # with a brand-new rank is rarely useful and the post-state
                # validator will reject it if the partition is empty.
                for scope in self._scopes_for_axis(state, axis.name, {axis.name: 0}):
                    yield Grow(
                        axis_name=axis.name,
                        new_size=axis.size + 1,
                        new_devices=[d],
                        scope=scope,
                    )
        elif isinstance(event, HealthOK):
            # Reset omega on this device to 1.0. Rebalance suffices.
            yield Rebalance(new_omega={event.device.id: 1.0})
        else:
            log.warning(f"planner: unknown event type {type(event).__name__}; no candidates")

    # -------------------------------------------------------------------------
    def _scopes_for_axis(
        self,
        state: "TrainingState",
        axis_name: str,
        affected_positions: dict[str, int],
    ):
        """Yield the candidate :class:`Scope` values to consider for ``axis_name``.

        Always yields ``Cohort`` (the existing rectangular path). Additionally
        yields ``Local(...)`` when:

          * the axis policy's normalized ``propagate`` is ``"local"``;
          * the mesh is currently rectangular (the ``_mesh_helpers`` only
            support rectangular -> heterogeneous transitions in this release);
          * the mesh has at least one *other* axis with size > 1 (otherwise
            Local degenerates to Cohort because the affected axis is the only
            dimension that can vary).
        """
        from fluidft.compute.objects import COHORT, Local

        yield COHORT

        try:
            axis_policy = self.policy.for_axis(axis_name)
        except Exception:
            return
        if axis_policy.propagate_normalized() != "local":
            return
        if not state.mesh.is_rectangular:
            # We don't yet support heterogeneous-on-heterogeneous Local Shrink.
            return
        other_axes = [a for a in state.mesh.axes if a.name != axis_name and a.size > 1]
        if not other_axes:
            return

        # Local scope says: "only the subgroup containing the failed device's
        # projection on the other axes is affected."  Use the concrete
        # positions computed by affected_axes rather than defaulting to 0.
        # This is required for DP x PP x TP layouts: a local PP recovery for a
        # failure in dp=1 must not rewrite dp=0.
        anchor = {
            a.name: affected_positions[a.name]
            for a in other_axes
            if a.name in affected_positions
        }
        if not anchor:
            return
        yield Local(anchor)


__all__ = ["Planner"]
