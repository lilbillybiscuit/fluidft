from __future__ import annotations

import fluidft as flft
from fluidft.backend.sim import PipelineRecoverySimulator
from fluidft.compute.axes import Replicated, Staged

from _state_helpers import make_state, small_param


def _with_pp_assignment(state, axis: str = "pp", layers: int = 8):
    state.layout.set_layer_assignment(
        axis,
        Staged.contiguous_assignment(layers, state.mesh.axis(axis).size),
    )
    state.layer_mem_bytes = 1024
    return state


def test_repartition_stage_drops_exact_failed_pp_position():
    state = _with_pp_assignment(
        make_state(
            mesh_shape=(4,),
            mesh_dim_names=("pp",),
            mesh_dim_types=(Staged(num_layers=8),),
            tensors=[small_param("w", shape=(16, 16))],
        )
    )

    transition = flft.RepartitionStage(axis_name="pp", failed_position=1)
    result = transition.apply(state)
    new_state = result.new_state

    assert new_state.mesh.axis("pp").size == 3
    assert [d.id for d in new_state.mesh.devices] == [0, 2, 3]
    assert new_state.devices[1].state is flft.DeviceState.FAILED
    assert new_state.layout.layer_assignment("pp") == [0, 0, 0, 1, 1, 1, 2, 2]
    assert result.plan == [
        "AbortPipelineWindow",
        "RollbackToBoundary(optimizer_step)",
        "RestoreStageState(source=dp_peer)",
        "RedistributeLayers(drop=1)",
        "MigrateOptLayers",
        "RebuildGroups(pp,3,exact)",
        "RebuildSchedule(exact)",
        "ReplayStep",
    ]
    assert flft.validate(new_state).ok


def test_pp_only_failure_uses_exact_repartition_not_generic_shrink():
    state = _with_pp_assignment(
        make_state(
            mesh_shape=(4,),
            mesh_dim_names=("pp",),
            mesh_dim_types=(Staged(num_layers=8),),
            tensors=[small_param("w", shape=(16, 16))],
        )
    )

    failed = state.mesh.devices[2]
    plan = flft.Planner(flft.Policy.default()).plan(state, flft.Loss(failed))

    assert isinstance(plan, flft.RepartitionStage)
    assert plan.axis_name == "pp"
    assert plan.failed_position == 2


def test_dp_redundant_pp_failure_drops_replica_first():
    state = _with_pp_assignment(
        make_state(
            mesh_shape=(2, 4),
            mesh_dim_names=("dp", "pp"),
            mesh_dim_types=(Replicated(), Staged(num_layers=8)),
            tensors=[small_param("w", shape=(16, 16))],
        )
    )

    # Row-major: id 6 is dp=1, pp=2.  With DP redundancy, the cheapest safe
    # policy is to drop the whole DP replica, not to try to salvage one stage.
    failed = state.mesh.devices[6]
    plan = flft.Planner(flft.Policy.default()).plan(state, flft.Loss(failed))

    assert isinstance(plan, flft.DropUnit)
    assert plan.axis_name == "dp"
    assert plan.axis_position == 1


def test_pipeline_recovery_simulator_aborts_repartitions_and_replays_one_step():
    state = _with_pp_assignment(
        make_state(
            mesh_shape=(4,),
            mesh_dim_names=("pp",),
            mesh_dim_types=(Staged(num_layers=8),),
            tensors=[small_param("w", shape=(16, 16))],
        )
    )
    sim = PipelineRecoverySimulator(
        state=state,
        planner=flft.Planner(flft.Policy.default()),
    )

    sim.begin_step(microbatches=4)
    recovery = sim.fail_device(1)

    assert recovery.transition == "RepartitionStage"
    assert recovery.lost_steps == 1
    assert recovery.pre_epoch == 0
    assert recovery.post_epoch == 1
    assert "AbortPipelineWindow" in recovery.ops
    assert "ReplayStep" in recovery.ops
    assert sim.state.mesh.axis("pp").size == 3
    assert [entry["kind"] for entry in sim.log] == [
        "step_started",
        "pipeline_window_aborted",
        "transition_committed",
        "step_replay_required",
    ]
