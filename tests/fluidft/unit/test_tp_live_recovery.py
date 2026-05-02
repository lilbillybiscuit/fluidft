"""Unit tests for live peer-assisted TP recovery (`liverecovery.md`)."""

from __future__ import annotations

import pytest

from fluidft.api.policy import Allow, RecoveryPolicy
from fluidft.backend.pytorch.heterogeneous_tp import (
    build_reshard_plan_for_region,
    plan_replica_reshard,
    shard_interval,
)
from fluidft.backend.pytorch.process_groups import (
    activate_in_global_order,
    build_replica_specs,
    ordered_group_specs,
)
from fluidft.backend.pytorch.reducer import (
    ReplicaShardSpec,
    plan_intervals,
    union_breakpoints,
)
from fluidft.core.state import (
    AxisCollection,
    AxisSpec,
    Device,
    DeviceState,
    LayoutState,
    MeshSpec,
    Organization,
    RealizationSpec,
    RegionKind,
    ReplicaLayout,
    ResourceEvent,
    StateRegion,
    derive_uniform_replicas,
)
from fluidft.realization.base import TensorParallelRealization


def _make_dp_tp_state(*, dp: int, tp: int, with_spares: int = 0, region_shape=(896, 896)):
    """Build a minimal DP×TP layout with optional spare ranks."""
    total = dp * tp + with_spares
    devices = {}
    for r in range(total):
        state = DeviceState.SPARE if r >= dp * tp else DeviceState.ACTIVE
        devices[str(r)] = Device(id=str(r), node_id="localhost", global_rank=r, state=state)
    mesh = MeshSpec(
        "train",
        AxisCollection((AxisSpec("dp", dp), AxisSpec("tp", tp))),
        tuple(str(r) for r in range(dp * tp)),
    )
    replicas = derive_uniform_replicas(mesh)
    regions = {
        "p0": StateRegion(
            "p0",
            RegionKind.PARAM,
            "exact",
            fqn="layers.0.attn.q_proj.weight",
            shape=region_shape,
            dtype="bfloat16",
        )
    }
    return LayoutState(
        devices=devices,
        organization=Organization(meshes={"train": mesh}, replicas=replicas),
        realizations=(
            RealizationSpec("dp0", "data_parallel", ("dp",)),
            RealizationSpec("tp0", "tensor_parallel", ("tp",)),
        ),
        regions=regions,
        policy=None,
    )


def test_propose_same_shape_swap_with_spare():
    state = _make_dp_tp_state(dp=2, tp=3, with_spares=2)
    policy = RecoveryPolicy(allow=[Allow.SwapSpare, Allow.Reshard, Allow.RestoreCheckpoint])
    events = (ResourceEvent.loss("5"),)
    candidates = TensorParallelRealization(axis="tp").propose(state, events, policy)
    actions = [c.action for c in candidates]
    assert "tp_same_shape_swap" in actions
    swap = next(c for c in candidates if c.action == "tp_same_shape_swap")
    assert swap.metadata["damaged_replica"] == "R1"
    assert swap.metadata["peer_replica"] == "R0"
    assert swap.metadata["spares_leased"] == [6]
    assert swap.metadata["replacements"] == {5: 6}


def test_propose_reduced_shape_no_spare():
    state = _make_dp_tp_state(dp=2, tp=4, with_spares=0)
    policy = RecoveryPolicy(allow=[Allow.SwapSpare, Allow.Reshard, Allow.RestoreCheckpoint])
    events = (ResourceEvent.loss("5"),)
    candidates = TensorParallelRealization(axis="tp").propose(state, events, policy)
    actions = [c.action for c in candidates]
    assert "tp_reduced_shape_repair" in actions
    repair = next(c for c in candidates if c.action == "tp_reduced_shape_repair")
    assert repair.metadata["damaged_replica"] == "R1"
    assert repair.metadata["old_tp_degree"] == 4
    assert repair.metadata["new_tp_degree"] == 2
    assert repair.metadata["retained_capacity"] == pytest.approx(0.75)


def test_state_unavailable_falls_back_to_checkpoint():
    """If both ranks of the only TP coordinate are gone, no peer source remains."""
    state = _make_dp_tp_state(dp=2, tp=2, with_spares=0)
    policy = RecoveryPolicy(allow=[Allow.SwapSpare, Allow.Reshard, Allow.RestoreCheckpoint])
    # Lose R0.T0 (rank 0) and R1.T0 (rank 2) — both ranks at TP idx 0 gone.
    events = (ResourceEvent.loss("0"), ResourceEvent.loss("2"))
    candidates = TensorParallelRealization(axis="tp").propose(state, events, policy)
    # Both replicas damaged → no healthy peer; only checkpoint paths should remain.
    actions = {c.action for c in candidates}
    assert "tp_same_shape_swap" not in actions
    assert "tp_reduced_shape_repair" not in actions


def test_slice_reshard_intervals_canonical():
    """`liverecovery.md` §10 canonical example: shape (16,16), k=4→2, fail idx=2."""
    plan = build_reshard_plan_for_region(
        fqn="x.weight",
        region_id="x",
        shape=(16, 16),
        shard_dim=0,
        old_tp=4,
        new_tp=2,
        failed_old_indices={2},
        old_ranks=(4, 5, 6, 7),
        new_ranks=(4, 5),
        peer_old_ranks=(0, 1, 2, 3),
    )
    moves = list(plan.moves)
    intervals = [m.global_interval for m in moves]
    assert intervals == [(0, 4), (4, 8), (8, 12), (12, 16)]
    notes = [m.note for m in moves]
    # The failed shard's interval [8,12) must come from the peer.
    assert moves[2].src_rank == 2
    assert moves[2].note == "peer_replica"
    # Interval [0,4) is dst's own old shard → local_reuse.
    assert moves[0].note == "local_reuse"
    # Survivor copies must come from the original replica's surviving ranks.
    assert moves[1].src_rank == 5 and moves[1].note == "local_survivor"
    assert moves[3].src_rank == 7 and moves[3].note == "local_survivor"


def test_shard_interval_uneven_division():
    # 17 elements over 4 shards: base=4, extra=1 → sizes (5, 4, 4, 4).
    intervals = [shard_interval(17, 4, i) for i in range(4)]
    assert intervals == [(0, 5), (5, 9), (9, 13), (13, 17)]


def test_per_replica_specs_global_ordering():
    replicas = {
        "R0": ReplicaLayout(replica_id="R0", tp_degree=4, ranks=(0, 1, 2, 3)),
        "R1": ReplicaLayout(replica_id="R1", tp_degree=2, ranks=(4, 7)),
    }
    specs = build_replica_specs(replicas, epoch=5)
    ordered = ordered_group_specs(list(specs))
    # creation_order must be stable + sorted, ids are deterministic.
    ids = [s.id for s in ordered]
    assert ids == ["tp:5:R0", "tp:5:R1"]
    assert specs[0].members == (0, 1, 2, 3)
    assert specs[1].members == (4, 7)


def test_plan_replica_reshard_full():
    state = _make_dp_tp_state(dp=2, tp=4, with_spares=0, region_shape=(16, 16))
    replicas = state.replicas
    plan = plan_replica_reshard(
        state,
        damaged_replica=replicas["R1"],
        peer_replica=replicas["R0"],
        new_tp=2,
        failed_old_indices={1},  # rank 5
    )
    assert plan.replica_id == "R1"
    assert plan.old_tp_degree == 4
    assert plan.new_tp_degree == 2
    assert plan.total_moves > 0


def test_logical_reducer_breakpoints_homogeneous():
    r0 = ReplicaShardSpec("R0", 2, (0, 1), ((0, 8), (8, 16)))
    r1 = ReplicaShardSpec("R1", 2, (2, 3), ((0, 8), (8, 16)))
    bps = union_breakpoints([r0, r1])
    assert bps == (0, 8, 16)
    plan = plan_intervals([r0, r1])
    assert [c.interval for c in plan] == [(0, 8), (8, 16)]


def test_logical_reducer_breakpoints_heterogeneous():
    r0 = ReplicaShardSpec("R0", 4, (0, 1, 2, 3), ((0, 4), (4, 8), (8, 12), (12, 16)))
    r1 = ReplicaShardSpec("R1", 2, (4, 5), ((0, 8), (8, 16)))
    bps = union_breakpoints([r0, r1])
    assert bps == (0, 4, 8, 12, 16)
    plan = plan_intervals([r0, r1])
    intervals = [c.interval for c in plan]
    assert intervals == [(0, 4), (4, 8), (8, 12), (12, 16)]
    # R1's owner rank for the first interval is the rank that owns [0,8) — rank 4.
    assert plan[0].owner_rank_per_replica == {"R0": 0, "R1": 4}
    # Local offset within R1's rank 4 for [4,8) is 4.
    assert plan[1].local_offset_per_replica["R1"] == 4
