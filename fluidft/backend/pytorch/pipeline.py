"""Pipeline-parallel runtime: layer-to-rank assignment + live migration.

A ``PipelineRuntime`` owns:

  - ``layer_factory(layer_idx) -> nn.Module`` — used to (re)materialize layers
    that arrive on a rank that didn't previously hold them.
  - ``current_assignment: list[int]`` — for each global layer index, the rank
    that currently owns it.
  - ``local_layers: dict[int, nn.Module]`` — the layer modules this rank
    actually holds (keyed by global layer index).
  - ``pipeline_ranks: tuple[int, ...]`` — surviving ranks on the pipeline axis.

``migrate_to(new_assignment, group, optimizer_state)`` does the real work:
for each layer whose owner changed between current and new assignment, the
old owner ``dist.send`` s the layer's parameters (and matching optimizer
state slots) to the new owner who ``dist.recv`` s them. The runtime updates
``current_assignment`` and ``local_layers`` in place.

The ``RecoveryPlanExecutor`` finds this object via
``session._objects["pipeline_runtime"]`` and invokes ``migrate_to`` from its
``MIGRATE_PP_LAYERS`` handler. ``build_stage`` and ``update_pipeline_ranks``
fulfil the same protocol for ``REBUILD_PIPELINE_SCHEDULE`` and
``UPDATE_PIPELINE_RANKS``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.distributed as dist
import torch.nn as nn


@dataclass
class _MigrationStats:
    moves: int = 0
    bytes_sent: int = 0
    bytes_recvd: int = 0


@dataclass
class PipelineRuntime:
    """Owns the layer→rank assignment for one pipeline axis and performs
    P2P parameter migrations when the assignment changes."""

    layer_factory: Callable[[int], nn.Module]
    """Build (or rebuild) a layer module given its global index. The factory
    must be deterministic so a layer rebuilt on a new rank starts from the
    same parameter shape; the actual values arrive via ``dist.recv``."""

    num_layers: int
    pipeline_ranks: tuple[int, ...]
    current_assignment: list[int] = field(default_factory=list)
    local_layers: dict[int, nn.Module] = field(default_factory=dict)
    device: torch.device | None = None

    def __post_init__(self):
        if not self.current_assignment:
            self.current_assignment = self._contiguous(self.num_layers, self.pipeline_ranks)
        my_rank = dist.get_rank() if dist.is_initialized() else 0
        for layer_idx, owner in enumerate(self.current_assignment):
            if owner == my_rank and layer_idx not in self.local_layers:
                m = self.layer_factory(layer_idx)
                if self.device is not None:
                    m = m.to(self.device)
                self.local_layers[layer_idx] = m

    @staticmethod
    def _contiguous(num_layers: int, ranks: tuple[int, ...]) -> list[int]:
        if not ranks:
            raise ValueError("ranks must be non-empty")
        base, extra = divmod(num_layers, len(ranks))
        out: list[int] = []
        for i, r in enumerate(ranks):
            chunk = base + (1 if i < extra else 0)
            out.extend([int(r)] * chunk)
        return out

    def stage_index(self) -> int:
        my_rank = dist.get_rank() if dist.is_initialized() else 0
        try:
            return self.pipeline_ranks.index(my_rank)
        except ValueError:
            return -1

    def num_stages(self) -> int:
        return len(self.pipeline_ranks)

    def update_pipeline_ranks(self, new_ranks: list[int] | tuple[int, ...]) -> None:
        new = tuple(int(r) for r in new_ranks)
        # Surviving rank set must be a subset of the original (you can't
        # spawn ranks via this API; admission goes through a separate path).
        if not set(new).issubset(set(self.pipeline_ranks)):
            raise ValueError(
                f"update_pipeline_ranks: new ranks {new} not a subset of "
                f"current {self.pipeline_ranks}"
            )
        self.pipeline_ranks = new

    def diff_assignments(
        self,
        new_assignment: list[int],
    ) -> list[tuple[int, int, int]]:
        """Returns (layer_idx, old_owner, new_owner) for every layer that
        changes hands between ``current_assignment`` and ``new_assignment``."""
        if len(new_assignment) != self.num_layers:
            raise ValueError(
                f"new_assignment length {len(new_assignment)} != num_layers {self.num_layers}"
            )
        return [
            (i, int(old), int(new))
            for i, (old, new) in enumerate(zip(self.current_assignment, new_assignment))
            if old != new
        ]

    def migrate_to(
        self,
        new_assignment: list[int],
        *,
        group: Any | None = None,
        optimizer_state: dict[int, list[torch.Tensor]] | None = None,
    ) -> _MigrationStats:
        """For every layer that moves, the old owner sends its params (and
        optimizer state slots, if provided) to the new owner via ``dist.send``;
        the new owner receives via ``dist.recv``. Ranks not involved in a
        given migration skip it.

        ``optimizer_state``: ``{layer_idx: [tensor, tensor, ...]}`` — for
        AdamW, that's typically two tensors per param (exp_avg, exp_avg_sq).
        Caller is responsible for keeping the per-layer slot order stable.
        """
        moves = self.diff_assignments(new_assignment)
        stats = _MigrationStats()
        my_rank = dist.get_rank()

        for layer_idx, old_owner, new_owner in moves:
            stats.moves += 1
            if my_rank == old_owner:
                module = self.local_layers.pop(layer_idx)
                for p in module.parameters():
                    dist.send(p.data.contiguous(), dst=new_owner, group=group)
                    stats.bytes_sent += p.numel() * p.element_size()
                if optimizer_state and layer_idx in optimizer_state:
                    for t in optimizer_state[layer_idx]:
                        dist.send(t.contiguous(), dst=new_owner, group=group)
                        stats.bytes_sent += t.numel() * t.element_size()
            elif my_rank == new_owner:
                # Materialize a fresh shell, then overwrite each param with
                # the bytes received over NCCL. The factory provides shape;
                # values come from the wire.
                module = self.layer_factory(layer_idx)
                if self.device is not None:
                    module = module.to(self.device)
                for p in module.parameters():
                    dist.recv(p.data, src=old_owner, group=group)
                    stats.bytes_recvd += p.numel() * p.element_size()
                if optimizer_state and layer_idx in optimizer_state:
                    for t in optimizer_state[layer_idx]:
                        dist.recv(t, src=old_owner, group=group)
                        stats.bytes_recvd += t.numel() * t.element_size()
                self.local_layers[layer_idx] = module
            # Other ranks: not involved in this layer, nothing to do.

        self.current_assignment = list(new_assignment)
        return stats

    def build_stage(self, *, example_input: Any | None = None, group: Any | None = None):
        """Return a minimal stage descriptor. A full PipelineStage would
        include a schedule, microbatch buffers, etc.; for the recovery
        contract, the executor only needs ``stage_index`` and ``num_stages``."""
        return _PipelineStage(
            stage_index=self.stage_index(),
            num_stages=self.num_stages(),
            local_layer_indices=tuple(sorted(self.local_layers.keys())),
        )


@dataclass(frozen=True)
class _PipelineStage:
    stage_index: int
    num_stages: int
    local_layer_indices: tuple[int, ...]


__all__ = ["PipelineRuntime", "_MigrationStats", "_PipelineStage"]
