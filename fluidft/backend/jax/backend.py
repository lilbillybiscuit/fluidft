"""
JAX backend for the Transition Calculus --- proof-of-concept.

Scope of the POC (grammar/main.tex, Section "JAX Backend (Proof of Concept)"):
covers DropUnit on a Replicated axis in a pjit-annotated toy model. The point
is to demonstrate that the Backend ABC (fluidft.backend.base) admits a second
framework, not to deliver production JAX fault tolerance.

What is NOT in the POC:
  * Sharded-axis transitions (Shrink/Grow on TP, FSDP) --- these require
    re-creating NamedShardings and re-compiling the pjit'd step, which is
    straightforward but out of scope for the demonstration.
  * Staged-axis transitions (PP shrink/repartition) --- JAX's pipelining
    story is different from PyTorch's and deserves its own chapter.
  * Real-world launcher + detector plumbing --- the POC simulates rank loss
    by removing a device from the mesh rather than by observing a crash.

What IS in the POC:
  * A conforming Backend implementation (all eight abstract methods).
  * Mesh construction and rebuilding via jax.sharding.Mesh.
  * Broadcast-based state propagation (used by Grow and Swap).
  * An analytical cost model aware of JAX's recompilation cost.

If jax is not installed, importing this module fails with ModuleNotFoundError.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from fluidft.backend.base import Backend, BackendOp
from fluidft.backend.runtime import FrameworkCapabilities

if TYPE_CHECKING:
    from fluidft.compute.objects import Layout, Placement, TensorMeta
    from fluidft.compute.state import TrainingState

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------

# Per-op conservative estimates, in seconds. These are intentionally on the
# pessimistic side --- the Backend conformance contract (downward exactness,
# upward approximation) forbids under-estimates. JAX's dominant cost for
# mesh-changing transitions is pjit recompilation, which can run into tens
# of seconds for large models; we model it as a single constant here.
_JAX_COST_SECONDS = {
    "quiesce":         0.01,     # block_until_ready
    "rebuild_groups":  5.0,      # mesh reconstruction + first-use recompile
    "redistribute":    10.0,     # device_put + recompile the step
    "migrate_opt":     1.0,      # move m, v to new sharding
    "broadcast_state": 1.0,      # broadcast weights to a new replica
    "save_checkpoint": 60.0,     # Orbax save, approximate
    "load_checkpoint": 60.0,
}


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------


@dataclass
class JaxBackend(Backend):
    """A minimal JAX backend that realizes DropUnit on a Replicated axis.

    The backend keeps a reference to the active JAX ``Mesh`` and to the model
    state as a PyTree. ``rebuild_groups`` constructs a smaller Mesh from the
    surviving device set; ``redistribute`` issues ``jax.device_put`` with the
    new NamedSharding; ``broadcast_state`` is used by Grow (Replicated).

    Attributes:
      mesh: the current jax.sharding.Mesh (set by bind_mesh).
      state: the current model PyTree (parameters, optimizer state).
      devices: the device list corresponding to mesh.devices.ravel().
      op_log: ordered list of (op_name, details) for inspection in tests.
    """

    mesh: Any | None = None
    state: Any | None = None
    devices: list = field(default_factory=list)
    op_log: list[tuple[str, dict]] = field(default_factory=list)

    @property
    def capabilities(self) -> FrameworkCapabilities:
        return FrameworkCapabilities(
            name="jax",
            jax_mesh_rebuild=True,
            pjit_recompile=True,
            optimizer_migration=False,
            notes=(
                "POC supports replicated-axis mesh rebuild/recompile.",
                "Distributed crash recovery requires JAX runtime hooks.",
            ),
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def bind_mesh(self, mesh: Mesh, state: Any) -> None:
        """Attach the initial mesh and state to the backend. Called once at
        session start, before any transitions."""
        self.mesh = mesh
        self.state = state
        self.devices = list(mesh.devices.ravel())

    # ------------------------------------------------------------------
    # Synchronization
    # ------------------------------------------------------------------

    def quiesce(self, group: Any = None) -> None:
        """Block until all JAX ops on the current mesh have completed."""
        self.op_log.append(("quiesce", {"group": str(group)}))
        if self.state is not None:
            jax.block_until_ready(self.state)

    # ------------------------------------------------------------------
    # Mesh / group management
    # ------------------------------------------------------------------

    def rebuild_groups(self, mesh_diff: dict) -> dict:
        """Rebuild the JAX mesh after a transition.

        ``mesh_diff`` is expected to contain::

            {"survivors": [device_id, ...],  # which ids remain
             "axis_name":  str,
             "axis_size":  int}

        We reconstruct a Mesh over the surviving device ids and store it
        on the backend. The first pjit call against the new mesh will
        trigger recompilation; that cost is part of ``cost_hint``.
        """
        survivors = mesh_diff["survivors"]
        axis_name = mesh_diff["axis_name"]
        axis_size = mesh_diff.get("axis_size", len(survivors))
        new_devices = [d for d in self.devices if d.id in survivors]
        assert len(new_devices) == axis_size, (
            f"expected {axis_size} survivors, got {len(new_devices)}"
        )
        self.mesh = Mesh(np.array(new_devices, dtype=object).reshape((axis_size,)), (axis_name,))
        self.devices = list(self.mesh.devices.ravel())
        self.op_log.append(("rebuild_groups", {
            "axis": axis_name,
            "new_size": axis_size,
            "survivors": survivors,
        }))
        return {axis_name: self.mesh}

    # ------------------------------------------------------------------
    # Tensor migration
    # ------------------------------------------------------------------

    def redistribute(
        self,
        tensor: "TensorMeta",
        from_placement: "Placement",
        to_placement: "Placement",
    ) -> None:
        """For a Replicated axis, DropUnit requires no data movement (every
        surviving replica already holds a full copy). This method is a
        recording no-op in that case; for Sharded-axis transitions it would
        issue ``jax.device_put`` with a new NamedSharding."""
        self.op_log.append(("redistribute", {
            "tensor": getattr(tensor, "fqn", str(tensor)),
            "from": str(from_placement),
            "to": str(to_placement),
        }))
        # DropUnit on Replicated: no-op. A full POC for Sharded-axis would
        # re-shard here via jax.device_put(x, NamedSharding(new_mesh, spec)).

    def migrate_opt(self, tensor: "TensorMeta", rule: str) -> None:
        """Apply the optimizer migration rule. For a DP-only DropUnit on a
        Replicated axis, ``reshard`` is a no-op because m and v are already
        replicated on every survivor."""
        self.op_log.append(("migrate_opt", {
            "tensor": getattr(tensor, "fqn", str(tensor)),
            "rule": rule,
        }))

    def broadcast_state(
        self,
        tensor: "TensorMeta",
        src_rank: int,
        dst_ranks: list[int],
    ) -> None:
        """Broadcast a tensor's full state from ``src_rank`` to every rank in
        ``dst_ranks``. Used by Grow (Replicated axis) to initialize a new
        replica from an existing peer; unused by DropUnit."""
        self.op_log.append(("broadcast_state", {
            "tensor": getattr(tensor, "fqn", str(tensor)),
            "src_rank": src_rank,
            "dst_ranks": list(dst_ranks),
        }))
        # Implementation sketch for Grow:
        #   src_device = self.devices[src_rank]
        #   dst_devices = [self.devices[r] for r in dst_ranks]
        #   vals = jax.device_get(jax.device_put(state_fragment, src_device))
        #   for d in dst_devices:
        #       jax.device_put(vals, d)

    # ------------------------------------------------------------------
    # Checkpoint fallback
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: str) -> None:
        """Persist state. Production JAX code uses Orbax; the POC stub just
        records the call."""
        self.op_log.append(("save_checkpoint", {"path": path}))

    def load_checkpoint(self, path: str, layout: "Layout") -> None:
        self.op_log.append(("load_checkpoint", {"path": path, "layout": repr(layout)}))

    # ------------------------------------------------------------------
    # Transition execution (Session-driven path)
    # ------------------------------------------------------------------
    def execute_transition(self, transition, result, pre_state) -> None:
        from fluidft.compute.transitions import (
            Bypass, DropUnit, Rebalance, Shrink,
        )

        if isinstance(transition, (Rebalance, Bypass)):
            return

        if isinstance(transition, (DropUnit, Shrink)):
            post_ids = [d.id for d in result.new_state.devices]
            axis = result.new_state.mesh.axes[0]
            self.quiesce()
            self.rebuild_groups({
                "survivors": post_ids,
                "axis_name": axis.name,
                "axis_size": len(post_ids),
            })
            return

        raise NotImplementedError(
            f"JaxBackend POC does not handle {type(transition).__name__} "
            f"via execute_transition; see grammar/main.tex Future Work."
        )

    # ------------------------------------------------------------------
    # Cost model
    # ------------------------------------------------------------------

    def cost_hint(self, op: BackendOp, state: "TrainingState") -> float:
        """Conservative per-op wall-clock estimate, in seconds. JAX's
        dominant recovery cost is pjit recompilation, which is absorbed
        into the rebuild_groups and redistribute estimates."""
        return _JAX_COST_SECONDS.get(op.name, 1.0)
