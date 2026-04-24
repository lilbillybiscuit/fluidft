"""
fluidft.observe -- Layer 2 of the Transition Calculus.

The observation layer: ClusterState, Event functor, Detector interface,
Recovery Boundaries. Nothing in this package may import torch or jax
at runtime; the module boundary is enforced by the CI lint.

See grammar/main.tex, Section "Layer 2 -- Observation".
"""

from fluidft.observe.events import (
    Event,
    Loss,
    NodeLoss,
    Degrade,
    Join,
    Preempt,
    HealthOK,
    affected_axes,
)
from fluidft.observe.detector import (
    Detector,
    EventSource,
    MockEventSource,
    NvrxHeartbeatSource,
    NvrxStragglerSource,
)
from fluidft.observe.boundary import (
    Session,
    Boundary,
    Snapshot,
)
from fluidft.observe.planning import (
    TransitionDecision,
    device_by_id,
    loss_event_for_device_id,
    plan_losses,
    plan_event,
    plan_loss_for_device_id,
)

__all__ = [
    "Event",
    "Loss",
    "NodeLoss",
    "Degrade",
    "Join",
    "Preempt",
    "HealthOK",
    "affected_axes",
    "Detector",
    "EventSource",
    "MockEventSource",
    "NvrxHeartbeatSource",
    "NvrxStragglerSource",
    "Session",
    "Boundary",
    "Snapshot",
    "TransitionDecision",
    "device_by_id",
    "loss_event_for_device_id",
    "plan_losses",
    "plan_event",
    "plan_loss_for_device_id",
]
