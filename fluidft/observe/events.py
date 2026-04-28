"""Fault and lifecycle events (grammar §1).

Events are inputs to the planner. Each carries enough information for `pos()`
(the per-axis position lookup, grammar Definition 2.8) to identify the affected
unit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fluidft.compute.objects import Device


@dataclass
class Event:
    """Base event class. Subclasses carry event-specific payload."""


@dataclass
class Loss(Event):
    """A device became unresponsive / NCCL error / heartbeat timeout."""

    device: "Device"


@dataclass
class NodeLoss(Event):
    """An entire node went down: all devices on the node are lost."""

    node_id: int
    devices: list["Device"]


@dataclass
class Degrade(Event):
    """A device is operational but degraded.

    `alpha` is the observed throughput multiplier in (0, 1]. The detector is
    responsible for measuring it (e.g., NVRx straggler detector's per-section
    timing ratio).
    """

    device: "Device"
    alpha: float


@dataclass
class Join(Event):
    """A new device became available (e.g., spare added, recovered node)."""

    device: "Device"


@dataclass
class Preempt(Event):
    """A device will be lost soon (cloud preemption notice). Lead time in seconds."""

    device: "Device"
    lead_seconds: float


@dataclass
class HealthOK(Event):
    """A previously degraded device recovered. Used to reset bypass / rebalance."""

    device: "Device"


def affected_axes(event: Event, mesh) -> dict[str, int]:
    """For an event, return {axis_name: position} on the given mesh.

    Implements grammar `pos()` lookup (Definition 2.8). Returns an empty dict if
    the event's device(s) are not on this mesh.
    """
    devices: list = []
    if isinstance(event, (Loss, Degrade, Join, Preempt, HealthOK)):
        devices = [event.device]
    elif isinstance(event, NodeLoss):
        devices = list(event.devices)
    if not devices:
        return {}
    # All devices must agree on a position to call this an axis-affecting event.
    out: dict[str, int] = {}
    for axis in mesh.axes:
        positions = set()
        for d in devices:
            try:
                positions.add(mesh.position(d, axis.name))
            except (ValueError, KeyError):
                pass
        if len(positions) == 1:
            out[axis.name] = next(iter(positions))
    return out
