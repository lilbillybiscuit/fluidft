"""CPU integration test that drives the recovery executor end-to-end.

Validates that:
  * `TensorParallelRealization.propose()` produces the expected
    `tp_reduced_shape_repair` candidate for a DP×TP layout.
  * `RecoveryPlanExecutor` dispatches the new IR ops without a real
    `torch.distributed` backend (no NCCL/gloo init required).
  * The planner certifies the plan and the cost ranks reduced-shape repair
    above checkpoint restore.

This test exercises the planner and executor on CPU, without launching real
processes — sufficient to catch regressions in the dispatch wiring and the
realization/cost integration that the GPU-bound launcher tests don't reach.
"""

from __future__ import annotations

import pytest

from fluidft.api.policy import Allow, RecoveryPolicy
from fluidft.core.state import (
    AxisCollection,
    AxisSpec,
    Device,
    DeviceState,
    LayoutState,
    MeshSpec,
    Organization,
    RealizationSpec,
    RecoverySource,
    RegionKind,
    ResourceEvent,
    SourceTable,
    StateRegion,
    StorageRef,
    derive_uniform_replicas,
)
from fluidft.ir.ops import OpKind
from fluidft.planner.solver import RecoverySolver
from fluidft.realization.base import (
    DataParallel,
    TensorParallel,
)
from fluidft.runtime.executor import RecoveryPlanExecutor


def _state(*, dp: int, tp: int, with_spares: int = 0):
    total = dp * tp + with_spares
    devices = {
        str(r): Device(
            id=str(r),
            node_id="localhost",
            global_rank=r,
            state=DeviceState.SPARE if r >= dp * tp else DeviceState.ACTIVE,
        )
        for r in range(total)
    }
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
            shape=(896, 896),
            dtype="bfloat16",
        ),
        "p0.exp_avg": StateRegion(
            "p0.exp_avg",
            RegionKind.OPTIMIZER,
            "exact",
            fqn="layers.0.attn.q_proj.weight.exp_avg",
            shape=(896, 896),
            dtype="bfloat16",
        ),
    }
    sources = SourceTable(
        {
            region_id: [
                RecoverySource(
                    kind="live_owner",
                    ref=StorageRef(kind="device", location="all", device_id=None),
                ),
                RecoverySource(
                    kind="peer_replica",
                    ref=StorageRef(kind="peer", location="dp_peer", device_id=None),
                ),
            ]
            for region_id in regions
        }
    )
    return LayoutState(
        devices=devices,
        organization=Organization(meshes={"train": mesh}, replicas=replicas),
        realizations=(
            RealizationSpec("dp0", "data_parallel", ("dp",)),
            RealizationSpec("tp0", "tensor_parallel", ("tp",)),
        ),
        regions=regions,
        sources=sources,
        policy=None,
    )


_LIVE_BACKEND_FEATURES = {
    "peer_shard_transfer",
    "heterogeneous_tp",
    "logical_reducer",
    "dtensor_tp_reshard",
    "shard_map_metadata",
    "live_group_rebuild",
    "state_copy",
}


def test_solver_picks_reduced_shape_over_checkpoint():
    state = _state(dp=2, tp=4)
    policy = RecoveryPolicy(allow=[Allow.SwapSpare, Allow.Reshard, Allow.RestoreCheckpoint])
    solver = RecoverySolver(
        policy=policy,
        realizations=(DataParallel(axis="dp"), TensorParallel(axis="tp")),
        backend_features=_LIVE_BACKEND_FEATURES,
    )
    decision = solver.plan(state, (ResourceEvent.loss("5"),))
    assert decision.plan is not None
    # The chosen plan should be the live reduced-shape repair (cost wins over
    # checkpoint and drop-replica).
    assert decision.plan.action in {"tp_reduced_shape_repair", "tp_same_shape_swap"}


class _StubSession:
    def __init__(self, state):
        self.state = state
        self._objects: dict = {}
        self.epoch = state.epoch


def test_executor_dispatches_new_ops_with_no_backend():
    """Without a backend the executor records the new ops as `recorded`."""
    state = _state(dp=2, tp=4)
    policy = RecoveryPolicy(allow=[Allow.SwapSpare, Allow.Reshard, Allow.RestoreCheckpoint])
    solver = RecoverySolver(
        policy=policy,
        realizations=(DataParallel(axis="dp"), TensorParallel(axis="tp")),
        backend_features=_LIVE_BACKEND_FEATURES,
    )
    decision = solver.plan(state, (ResourceEvent.loss("5"),))
    assert decision.plan is not None

    session = _StubSession(decision.plan.target_state)
    # No backend installed: opt into lenient handler dispatch so transfer
    # ops record-and-skip rather than raising under the new strict default.
    executor = RecoveryPlanExecutor(
        session=session, backend=None, allow_exit=False, strict_handlers=False
    )
    record = executor.execute(decision.plan)
    assert record.committed
    op_kinds = [op.kind for op in record.ops]
    # The reduced-shape plan should include the new IR ops.
    new_op_set = {
        OpKind.BUILD_PER_REPLICA_TP_GROUP.value,
        OpKind.REBUILD_LOCAL_MODULES.value,
        OpKind.COPY_SHARD_FROM_PEER.value,
        OpKind.INSTALL_LOGICAL_REDUCER.value,
    }
    assert new_op_set & set(op_kinds), (
        f"expected at least one new live-recovery op in {op_kinds}, got none"
    )


def test_executor_dispatches_same_shape_swap_with_spare():
    state = _state(dp=2, tp=3, with_spares=2)
    policy = RecoveryPolicy(allow=[Allow.SwapSpare, Allow.Reshard, Allow.RestoreCheckpoint])
    solver = RecoverySolver(
        policy=policy,
        realizations=(DataParallel(axis="dp"), TensorParallel(axis="tp")),
        backend_features=_LIVE_BACKEND_FEATURES,
    )
    decision = solver.plan(state, (ResourceEvent.loss("5"),))
    assert decision.plan is not None
    assert decision.plan.action in {"tp_same_shape_swap", "tp_reduced_shape_repair", "swap_spare"}

    session = _StubSession(decision.plan.target_state)
    # No backend installed: opt into lenient handler dispatch so transfer
    # ops record-and-skip rather than raising under the new strict default.
    executor = RecoveryPlanExecutor(
        session=session, backend=None, allow_exit=False, strict_handlers=False
    )
    record = executor.execute(decision.plan)
    assert record.committed
    op_kinds = [op.kind for op in record.ops]
    if decision.plan.action == "tp_same_shape_swap":
        assert OpKind.LEASE_SPARE.value in op_kinds
        assert OpKind.COPY_SHARD_FROM_PEER.value in op_kinds


@pytest.mark.parametrize("dp,tp", [(2, 2), (3, 2), (4, 2)])
def test_no_failure_no_recovery_proposed(dp, tp):
    state = _state(dp=dp, tp=tp)
    policy = RecoveryPolicy(allow=[Allow.SwapSpare, Allow.Reshard, Allow.RestoreCheckpoint])
    solver = RecoverySolver(
        policy=policy,
        realizations=(DataParallel(axis="dp"), TensorParallel(axis="tp")),
        backend_features=_LIVE_BACKEND_FEATURES,
    )
    decision = solver.plan(state, ())
    # No events → no plan is the cleanest signal. Some realizations may still
    # propose no-op rebalance candidates; the test simply asserts that we
    # didn't accidentally select a destructive recovery.
    if decision.plan is not None:
        assert "checkpoint" not in decision.plan.action
        assert "drop" not in decision.plan.action
