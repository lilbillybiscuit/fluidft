"""Unit tests for the heterogeneous-DP-aware DDP comm hook.

These tests exercise the wiring done in ``backend/pytorch/ddp_hooks.py``
and ``backend/pytorch/adapter.py:install_logical_reducer``:

  * The ``LogicalReducerHookState.is_heterogeneous`` predicate behaves
    correctly across the homogeneous-reducer, missing-specs, and full
    heterogeneous-with-specs combinations.
  * The DDP-side feature flag flips to True now that the hook is real.
  * ``_derive_heterogeneous_specs`` produces matching specs for a uniform
    mesh, and produces differing specs for a mesh whose replicas have
    different TP degrees.
  * ``install_logical_reducer`` installs the hook on a stub DDP module
    when the session has one, and exposes ``hook_installed=True`` in its
    return payload.

The tests stay below the DDP collective layer (no real all-reduce) so
they run in any Python env that can import torch.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from fluidft.backend.pytorch.ddp_hooks import (  # noqa: E402
    LogicalReducerHookState,
    WeightedDDPState,
    _HETEROGENEOUS_REDUCER_HOOK_INSTALLED,
    install_logical_reduce_hook,
    logical_reduce_hook,
)
from fluidft.backend.pytorch.reducer import (  # noqa: E402
    LogicalIntervalReducer,
    ReplicaShardSpec,
)


pytestmark = pytest.mark.requires_torch


def _weighted(rank: int = 0, ranks: tuple[int, ...] = (0, 1)) -> WeightedDDPState:
    return WeightedDDPState(
        process_group=None,
        rank_to_weight={r: 1.0 for r in ranks},
        local_rank=rank,
        group_ranks=ranks,
        version=1,
    )


def _reducer(homogeneous: bool, rank: int = 0) -> LogicalIntervalReducer:
    return LogicalIntervalReducer(
        rank=rank,
        weights={"r0": 1.0, "r1": 1.0},
        cross_replica_group=None,
        homogeneous=homogeneous,
    )


def test_feature_flag_is_set_true():
    """The gate the adapter consults must be True now that the hook ships."""

    assert _HETEROGENEOUS_REDUCER_HOOK_INSTALLED is True


def test_state_is_heterogeneous_only_when_reducer_and_specs_agree():
    """All three failure modes degrade to the homogeneous fast path."""

    weighted = _weighted()

    # No reducer at all → homogeneous.
    s = LogicalReducerHookState(weighted=weighted, reducer=None)
    assert s.is_heterogeneous is False

    # Reducer says homogeneous → homogeneous.
    s = LogicalReducerHookState(weighted=weighted, reducer=_reducer(True))
    assert s.is_heterogeneous is False

    # Heterogeneous reducer but no specs populated → homogeneous (fail-closed).
    s = LogicalReducerHookState(weighted=weighted, reducer=_reducer(False))
    assert s.is_heterogeneous is False

    # Both heterogeneous and populated → heterogeneous.
    s = LogicalReducerHookState(
        weighted=weighted,
        reducer=_reducer(False),
        heterogeneous_specs={
            "layer.weight": [
                ReplicaShardSpec("r0", 4, (0, 1, 2, 3), ((0, 16), (16, 32), (32, 48), (48, 64))),
                ReplicaShardSpec("r1", 2, (4, 5), ((0, 32), (32, 64))),
            ],
        },
        heterogeneous_shard_dims={"layer.weight": 1},
    )
    assert s.is_heterogeneous is True


def test_install_replaces_comm_hook_on_stub_module():
    """The install helper records its state on a duck-typed DDP module."""

    captured = {}

    class StubDDP:
        process_group = "STUB_PG"

        def register_comm_hook(self, state, hook):
            captured["state"] = state
            captured["hook"] = hook

    weighted = _weighted()
    reducer = _reducer(True)
    state = install_logical_reduce_hook(
        StubDDP(),
        weighted=weighted,
        reducer=reducer,
        param_fqns={1: "layer.weight"},
        heterogeneous_specs={},
        heterogeneous_shard_dims={},
    )
    assert captured["hook"] is logical_reduce_hook
    assert captured["state"] is state
    # The state object inherited the stub's process_group when weighted's was None.
    assert state.weighted.process_group == "STUB_PG"


def test_derive_heterogeneous_specs_uniform_mesh_returns_empty():
    """A mesh where every replica has the same TP degree needs no logical reducer."""

    from fluidft.backend.pytorch.adapter import _derive_heterogeneous_specs
    from fluidft.core.state import (
        AxisCollection,
        AxisSpec,
        Device,
        DeviceState,
        LayoutState,
        MeshSpec,
        Organization,
        ReplicaLayout,
        SourceTable,
        OwnershipTable,
        ProcessGroupRegistry,
        BoundaryStack,
        CheckpointRegistry,
    )

    # Two replicas, both at TP=2.
    mesh = MeshSpec(
        name="train",
        axes=AxisCollection((AxisSpec("dp", 2), AxisSpec("tp", 2))),
    )
    devices = {
        f"d{i}": Device(id=f"d{i}", state=DeviceState.ACTIVE, node_id="n0", local_rank=i)
        for i in range(4)
    }
    organization = Organization(
        meshes={"train": mesh},
        replicas={
            "r0": ReplicaLayout("r0", tp_degree=2, ranks=(0, 1), tp_group_id="g0"),
            "r1": ReplicaLayout("r1", tp_degree=2, ranks=(2, 3), tp_group_id="g1"),
        },
    )
    state = LayoutState(
        devices=devices,
        organization=organization,
        policy=None,
        topology=None,
        placements=None,
        realizations=(),
        layout=None,
        regions={},
        shard_maps={},
        ownership=OwnershipTable(),
        sources=SourceTable(),
        groups=ProcessGroupRegistry(),
        boundaries=BoundaryStack(),
        checkpoints=CheckpointRegistry(),
        epoch=1,
        metadata={},
    )

    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(
                [torch.nn.Linear(8, 16, bias=False)]
            )

    specs, dims = _derive_heterogeneous_specs(model=ToyModel(), layout_state=state)
    assert specs == {} and dims == {}


def test_derive_heterogeneous_specs_mixed_tp_degrees():
    """A mesh with TP=2 and TP=4 replicas produces non-empty specs for shardable params."""

    from fluidft.backend.pytorch.adapter import _derive_heterogeneous_specs
    from fluidft.core.state import (
        AxisCollection,
        AxisSpec,
        BoundaryStack,
        CheckpointRegistry,
        Device,
        DeviceState,
        LayoutState,
        MeshSpec,
        Organization,
        OwnershipTable,
        ProcessGroupRegistry,
        ReplicaLayout,
        SourceTable,
    )

    mesh = MeshSpec(
        name="train",
        axes=AxisCollection((AxisSpec("dp", 2), AxisSpec("tp", 4))),
    )
    devices = {
        f"d{i}": Device(id=f"d{i}", state=DeviceState.ACTIVE, node_id="n0", local_rank=i)
        for i in range(6)
    }
    organization = Organization(
        meshes={"train": mesh},
        replicas={
            "r0": ReplicaLayout("r0", tp_degree=4, ranks=(0, 1, 2, 3), tp_group_id="g0"),
            "r1": ReplicaLayout("r1", tp_degree=2, ranks=(4, 5), tp_group_id="g1"),
        },
    )
    state = LayoutState(
        devices=devices,
        organization=organization,
        policy=None,
        topology=None,
        placements=None,
        realizations=(),
        layout=None,
        regions={},
        shard_maps={},
        ownership=OwnershipTable(),
        sources=SourceTable(),
        groups=ProcessGroupRegistry(),
        boundaries=BoundaryStack(),
        checkpoints=CheckpointRegistry(),
        epoch=1,
        metadata={},
    )

    # The shape (16, 32) is divisible by both 4 and 2 along each dim, so
    # the helper must produce two replica specs that disagree on intervals.
    class ToyTPModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # Use names that match the column-parallel heuristic
            # (q_proj.weight is treated as column-parallel → shard dim 0).
            self.q_proj = torch.nn.Linear(32, 16, bias=False)

    specs, dims = _derive_heterogeneous_specs(
        model=ToyTPModel(), layout_state=state
    )
    assert "q_proj.weight" in specs
    rs = specs["q_proj.weight"]
    assert len(rs) == 2
    assert rs[0].tp_degree == 4 and rs[1].tp_degree == 2
    assert rs[0].intervals != rs[1].intervals
    assert dims["q_proj.weight"] in (0, 1)
