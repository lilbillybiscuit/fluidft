"""Axis types: Replicated, Sharded, Staged.

Per grammar §2.2, an axis type provides six operations that determine how the
axis behaves under transitions. Adding a new parallelism strategy (Expert
Parallel, Context Parallel, etc.) means defining a new AxisType subclass; no
grammar rules change.
"""

from fluidft.compute.axes.base import AxisType
from fluidft.compute.axes.replicated import Replicated
from fluidft.compute.axes.sharded import Sharded
from fluidft.compute.axes.staged import Staged

__all__ = ["AxisType", "Replicated", "Sharded", "Staged"]
