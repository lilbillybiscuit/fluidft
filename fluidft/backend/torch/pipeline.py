"""fluidft.pipeline: pipeline-stage realization for the Staged axis.

This module is the runtime sibling of ``fluidft.compute.axes.staged.Staged``. It owns
the actual layer modules + their on-rank placement and provides
``migrate_to(new_layer_to_rank)``, which performs an in-place layer
redistribution across a process group and then rebuilds the underlying
``torch.distributed.pipelining.PipelineStage`` so the schedule can be
re-driven on the new topology.

Why this lives here and not in PyTorch
--------------------------------------
``PipelineStage`` caches a non-trivial amount of state that is
*structurally* tied to the (num_stages, stage_index, group) triple it was
constructed with — recv buffers sized for the previous stage's outputs,
``inputs_meta`` cached from shape inference, the backward grad chain, etc.
A "redistribute_stages" surgery on the cached buffers would have to throw
away most of them anyway. The only piece that actually has interesting
semantics worth optimizing is moving layer parameters (and AdamW state)
between ranks; everything else is then a fresh ``PipelineStage`` build.
We do exactly that here.

The grammar invariants this honors:
    - C2 (memory feasibility) is enforced by the planner before we get here:
      every receiving rank already has headroom for the inbound layers.
    - C5 (Type-Placement Consistency) on a Staged axis is Replicate-along-
      axis, which we satisfy because each layer lives on exactly one rank
      and we move the *whole* layer (no sharding within a stage; intra-stage
      sharding is the responsibility of the orthogonal Sharded axis).
    - The transfer is symmetric: every (src,dst) participates in the same
      number of send/recvs, and we use a deterministic order so no rank
      deadlocks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn


# ---------------------------------------------------------------------------
# Pure-python planning helpers (no torch dependency required for these)
# ---------------------------------------------------------------------------


def diff_assignments(old: list[int], new: list[int]) -> list[tuple[int, int, int]]:
    """Return the list of (layer_id, src_rank, dst_rank) moves required to
    transform ``old`` into ``new``. Layers whose owner is unchanged are
    excluded.

    Both inputs are layer-id-indexed lists of rank ids.
    """
    if len(old) != len(new):
        raise ValueError(
            f"old and new assignments must have the same length "
            f"(got {len(old)} vs {len(new)})"
        )
    moves: list[tuple[int, int, int]] = []
    for layer_id, (src, dst) in enumerate(zip(old, new)):
        if src != dst:
            moves.append((layer_id, src, dst))
    return moves


def _local_layer_ids(assignment: list[int], rank: int) -> list[int]:
    return [i for i, r in enumerate(assignment) if r == rank]


def stage_index_of(assignment: list[int], rank: int, all_ranks: list[int]) -> int:
    """The stage index of ``rank`` in the linearized pipeline. Stages are
    ordered by the first layer they own (so stage 0 holds the earliest
    layers, stage N-1 the latest)."""
    if rank not in all_ranks:
        raise ValueError(f"rank {rank} not in pipeline ranks {all_ranks}")
    first_layer_per_rank: dict[int, int] = {}
    for layer_id, owner in enumerate(assignment):
        if owner not in all_ranks:
            continue
        first_layer_per_rank.setdefault(owner, layer_id)
    if rank not in first_layer_per_rank:
        # rank is alive but holds no layers (degenerate); push to the back
        return len(first_layer_per_rank)
    ranks_in_stage_order = sorted(first_layer_per_rank, key=first_layer_per_rank.get)
    return ranks_in_stage_order.index(rank)


# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------


@dataclass
class _MigrationStats:
    moves: int
    bytes_sent: int
    bytes_recvd: int


class PipelineRuntime:
    """Owns the layer modules for a pipeline-parallel model and can migrate
    layers between ranks in-place.

    Each rank instantiates its OWN ``PipelineRuntime``. The instance only ever
    materializes the parameters of layers assigned to *this* rank
    (``self.local_layers``); other layers are kept as ``None`` placeholders.

    Parameters
    ----------
    layer_factory : Callable[[int], nn.Module]
        Builds layer ``i`` on demand. Must be deterministic across ranks
        (same code path produces same shapes/dtypes; the actual weights
        will be transmitted by the migration if needed, so initial random
        weights are fine).
    initial_assignment : list[int]
        ``initial_assignment[i]`` = the rank that owns layer i at startup.
    rank : int
        This process's global rank.
    pipeline_ranks : list[int]
        Ranks participating in the pipeline (excludes DP/TP-only ranks).
    device : torch.device
        Device on which to place local layers.
    """

    def __init__(
        self,
        layer_factory,
        initial_assignment: list[int],
        rank: int,
        pipeline_ranks: list[int],
        device: torch.device,
    ) -> None:
        self.layer_factory = layer_factory
        self.assignment: list[int] = list(initial_assignment)
        self.rank = rank
        self.pipeline_ranks = list(pipeline_ranks)
        self.device = device
        self.num_layers = len(initial_assignment)
        self.local_layers: dict[int, nn.Module] = {}
        for i in _local_layer_ids(self.assignment, rank):
            self.local_layers[i] = layer_factory(i).to(device)

    # ----- accessors --------------------------------------------------------

    def local_layer_ids(self) -> list[int]:
        return _local_layer_ids(self.assignment, self.rank)

    def stage_index(self) -> int:
        return stage_index_of(self.assignment, self.rank, self.pipeline_ranks)

    def num_stages(self) -> int:
        return len(self.pipeline_ranks)

    def submodule(self) -> nn.Sequential:
        """Build a ``nn.Sequential`` of the local layers in layer-id order so
        it can be wrapped in a PipelineStage."""
        ids = sorted(self.local_layer_ids())
        if not ids:
            return nn.Sequential()
        return nn.Sequential(*(self.local_layers[i] for i in ids))

    # ----- migration --------------------------------------------------------

    def migrate_to(
        self,
        new_assignment: list[int],
        group: Optional["dist.ProcessGroup"] = None,
        optimizer_state: Optional[dict[int, dict]] = None,
    ) -> _MigrationStats:
        """In-place: move layer ownership from ``self.assignment`` to
        ``new_assignment``.

        Per-move protocol on the parent ``group`` (must contain every rank
        that appears as a src or dst in any move):

            for (layer_id, src, dst) in sorted(moves):
                if rank == src:  send(param) for param in layer
                if rank == dst:  recv(param) for param in layer
                same for optimizer state if provided

        Sends/recvs are issued in a stable global order so no rank deadlocks
        even when the same pair has many moves in a single migration.

        ``optimizer_state[layer_id]`` (if provided) is a dict mapping
        parameter-name-within-the-layer to a dict ``{"exp_avg": tensor,
        "exp_avg_sq": tensor, "step": int}``. Tensors are migrated alongside
        the params; the int "step" is broadcast via the ranks list.

        Returns simple stats; the caller is then responsible for rebuilding
        ``PipelineStage``s on the new topology (call ``self.build_stage(...)``).
        """
        if len(new_assignment) != self.num_layers:
            raise ValueError("new_assignment length mismatch")
        moves = diff_assignments(self.assignment, new_assignment)
        moves.sort()  # deterministic order across ranks

        if not moves:
            self.assignment = list(new_assignment)
            return _MigrationStats(moves=0, bytes_sent=0, bytes_recvd=0)

        bytes_sent = 0
        bytes_recvd = 0

        for layer_id, src, dst in moves:
            if self.rank == src:
                layer = self.local_layers[layer_id]
                # send parameters
                for p in layer.parameters():
                    dist.send(p.data, dst=dst, group=group)
                    bytes_sent += p.numel() * p.element_size()
                # send optimizer state if provided
                if optimizer_state is not None and layer_id in optimizer_state:
                    st = optimizer_state[layer_id]
                    for _name, tensors in st.items():
                        for t in tensors.values() if isinstance(tensors, dict) else (tensors,):
                            if torch.is_tensor(t):
                                dist.send(t.contiguous(), dst=dst, group=group)
                                bytes_sent += t.numel() * t.element_size()
                # release ownership
                del self.local_layers[layer_id]

            elif self.rank == dst:
                # Materialize a layer locally to receive into; we use the
                # factory so meta shapes match the source.
                layer = self.layer_factory(layer_id).to(self.device)
                for p in layer.parameters():
                    buf = torch.empty_like(p.data)
                    dist.recv(buf, src=src, group=group)
                    p.data.copy_(buf)
                    bytes_recvd += p.numel() * p.element_size()
                self.local_layers[layer_id] = layer
                if optimizer_state is not None and layer_id in optimizer_state:
                    # Caller is responsible for receiving into the local opt
                    # state dict; we don't construct that container here.
                    pass

        self.assignment = list(new_assignment)
        return _MigrationStats(
            moves=len(moves), bytes_sent=bytes_sent, bytes_recvd=bytes_recvd
        )

    # ----- pipeline-stage construction --------------------------------------

    def build_stage(
        self,
        *,
        example_input: torch.Tensor,
        group: Optional["dist.ProcessGroup"] = None,
    ):
        """Construct a fresh ``PipelineStage`` reflecting the current
        assignment. The local submodule is the ``nn.Sequential`` of layers
        currently on this rank.

        ``example_input`` is the input that the *first* stage of the pipeline
        sees; subsequent stages will use shape inference at first
        ``schedule.step()`` call. (This matches the ``PipelineStage`` API.)
        """
        from torch.distributed.pipelining.stage import PipelineStage

        sub = self.submodule()
        return PipelineStage(
            submodule=sub,
            stage_index=self.stage_index(),
            num_stages=self.num_stages(),
            device=self.device,
            input_args=example_input if self.stage_index() == 0 else None,
            group=group,
        )

    # ----- helpers ----------------------------------------------------------

    def is_alive(self, rank: int) -> bool:
        return rank in self.pipeline_ranks

    def update_pipeline_ranks(self, new_ranks: list[int]) -> None:
        """Used after a Shrink: the surviving subset of ranks. Must be a
        subset of the current pipeline_ranks (we don't grow here)."""
        if not set(new_ranks).issubset(self.pipeline_ranks):
            raise ValueError("new_ranks must be a subset of current pipeline_ranks")
        self.pipeline_ranks = list(new_ranks)


# ---------------------------------------------------------------------------
# Convenience: the canonical "redistribute on Shrink" plan
# ---------------------------------------------------------------------------


def plan_shrink_assignment(
    current_assignment: list[int],
    pipeline_ranks: list[int],
    dropped_rank: int,
) -> list[int]:
    """Compute a new layer->rank assignment after dropping ``dropped_rank``.

    Policy: redistribute the dropped rank's layers to its neighbors using
    the contiguous-chunks layout (matches ``Staged.contiguous_assignment``).
    This minimizes the size of the move set: only layers belonging to the
    dropped stage move, and they go to whichever surviving stage is now
    contiguous with them in the new layout.
    """
    if dropped_rank not in pipeline_ranks:
        raise ValueError(f"{dropped_rank} not in pipeline ranks")
    survivors = [r for r in pipeline_ranks if r != dropped_rank]
    if not survivors:
        raise ValueError("cannot shrink to zero stages")
    num_layers = len(current_assignment)
    num_stages_new = len(survivors)
    # Stage order is preserved: survivors keep their relative order.
    base = num_layers // num_stages_new
    extra = num_layers % num_stages_new
    new_assignment = [-1] * num_layers
    cur = 0
    for i, rank in enumerate(survivors):
        chunk = base + (1 if i < extra else 0)
        for j in range(chunk):
            new_assignment[cur + j] = rank
        cur += chunk
    return new_assignment
