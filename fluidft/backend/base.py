"""
The Backend interface --- the conformance contract between the framework-neutral
specification (Layers 1-3) and a specific execution framework (Layer 4).

A conforming backend implements eight operations with framework-neutral semantic
contracts. The operation names correspond one-to-one to the plan ops defined in
grammar/main.tex Section "Migration Plans".

Conformance requirements:
  (i)  each operation preserves C1-C5: the post-condition implies validity of
       the target training state;
  (ii) `cost_hint` is a CONSERVATIVE upper bound on wall-clock cost;
       overestimates are admissible, underestimates are not;
  (iii) events delivered across boundary crossings are serialized.

Backends are free to extend this interface with additional framework-specific
operations; the Backend ABC names only the minimum contract.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from fluidft.compute.objects import Layout, Placement, TensorMeta
    from fluidft.compute.state import TrainingState
    from fluidft.compute.transitions._helpers import TransitionResult


@dataclass(frozen=True)
class BackendOp:
    """A single op in a migration plan. Framework-neutral; the backend
    dispatches on `name` to the corresponding method."""
    name: str
    kwargs: dict


class Backend(ABC):
    """The Layer 4 conformance interface.

    Every method has a framework-neutral semantic contract (documented below).
    Concrete backends (PyTorch, JAX, Ray, simulation) implement each method
    over their own substrate.
    """

    # ------------------------------------------------------------------
    # Synchronization
    # ------------------------------------------------------------------
    @abstractmethod
    def quiesce(self, group: Any) -> None:
        """Drain in-flight collectives on `group`. Postcondition: no pending
        work on any participating rank."""

    # ------------------------------------------------------------------
    # Process group / mesh topology
    # ------------------------------------------------------------------
    @abstractmethod
    def rebuild_groups(self, mesh_diff: Any) -> dict:
        """Apply a mesh diff to produce new process groups. Returns a mapping
        of group-name -> group-handle suitable for subsequent collective ops."""

    # ------------------------------------------------------------------
    # Tensor migration
    # ------------------------------------------------------------------
    @abstractmethod
    def redistribute(
        self,
        tensor: "TensorMeta",
        from_placement: "Placement",
        to_placement: "Placement",
    ) -> None:
        """Move `tensor` from `from_placement` to `to_placement`. Postcondition:
        tensor is physically placed according to `to_placement` on all
        participating devices; C1 holds for the new placement."""

    @abstractmethod
    def migrate_opt(self, tensor: "TensorMeta", rule: str) -> None:
        """Apply the optimizer migration rule (`reshard`, `reset`, `rescale`)
        to the `m` and `v` tensors of the AdamW state for `tensor`.
        Postcondition: C4 holds for `tensor`'s optimizer state."""

    @abstractmethod
    def broadcast_state(
        self,
        tensor: "TensorMeta",
        src_rank: int,
        dst_ranks: list[int],
    ) -> None:
        """Copy `tensor`'s full state from `src_rank` to every rank in
        `dst_ranks`. Used by Grow (Replicated axis) and Swap."""

    # ------------------------------------------------------------------
    # Checkpoint fallback
    # ------------------------------------------------------------------
    @abstractmethod
    def save_checkpoint(self, path: str) -> None:
        """Persist the current training state to durable storage at `path`."""

    @abstractmethod
    def load_checkpoint(self, path: str, layout: "Layout") -> None:
        """Load state from `path` into the provided `layout`. Handles
        resharding transparently if the saved layout differs."""

    # ------------------------------------------------------------------
    # Cost model
    # ------------------------------------------------------------------
    @abstractmethod
    def cost_hint(self, op: BackendOp, state: "TrainingState") -> float:
        """Return a CONSERVATIVE upper-bound estimate of the wall-clock cost
        of `op` on the current backend, in seconds. Overestimates are admissible;
        underestimates violate the conformance contract."""

    # ------------------------------------------------------------------
    # Plan execution (convenience)
    # ------------------------------------------------------------------
    def apply(self, result: "TransitionResult") -> None:
        """Execute a plan by dispatching each op to the corresponding method.
        Default implementation routes by `op.name`; subclasses may override
        for framework-specific plan execution."""
        for op in result.ops:
            method = getattr(self, op.name, None)
            if method is None:
                raise NotImplementedError(
                    f"Backend {type(self).__name__} does not implement op {op.name!r}"
                )
            method(**op.kwargs)

    # ------------------------------------------------------------------
    # Transition execution (the closed-Session contract)
    # ------------------------------------------------------------------
    def execute_transition(
        self,
        transition: Any,
        result: "TransitionResult",
        pre_state: "TrainingState",
    ) -> None:
        """Realize a planned transition on this backend.

        ``Session`` calls this inside ``_handle_event_at_boundary`` once the
        planner has chosen a transition and :meth:`apply` has produced the
        logical post-state. Concrete backends inspect ``transition`` to
        decide which op sequence to issue (e.g., quiesce + rebuild_groups
        for a DropUnit, broadcast_state for a Grow, etc.).

        Default implementation is a no-op, which is correct for pure-spec
        testing and for transitions whose only effect is on the logical
        state. The PyTorch, JAX, and simulation backends override it.
        """
        pass
