from __future__ import annotations

import fluidft as flft
from fluidft.backend.runtime import FrameworkCapabilities

from tests.unit._state_helpers import make_state, small_param


def _runtime_dp(dp: int = 4) -> flft.RuntimeState:
    state = make_state(
        mesh_shape=(dp,),
        mesh_dim_names=("dp",),
        mesh_dim_types=(flft.Replicated(),),
        tensors=[small_param()],
    )
    spec = flft.parallelism("dp").bind(flft.data_parallel("dp"))
    return flft.RuntimeState(
        training=state,
        parallelism=spec,
        regions=(
            flft.region(
                "params",
                "params",
                sources=(flft.source("live_device_memory"), flft.source("peer_replica")),
            ),
            flft.region(
                "optimizer",
                "optimizer",
                sources=(flft.source("live_device_memory"), flft.source("peer_replica")),
            ),
        ),
    )


def _runtime_dp_pp() -> flft.RuntimeState:
    state = make_state(
        mesh_shape=(2, 4),
        mesh_dim_names=("dp", "pp"),
        mesh_dim_types=(flft.Replicated(), flft.Staged(num_layers=8)),
        tensors=[small_param()],
    )
    state.layout.set_layer_assignment("pp", flft.Staged.contiguous_assignment(8, 4))
    spec = (
        flft.parallelism("dp", "pp")
        .bind(flft.data_parallel("dp"))
        .bind(flft.pipeline_parallel("pp", state_source="dp_peer"))
    )
    return flft.RuntimeState(
        training=state,
        parallelism=spec,
        regions=(
            flft.region("params", "params", sources=(flft.source("dp_peer"),)),
            flft.region("optimizer", "optimizer", sources=(flft.source("dp_peer"),)),
        ),
    )


def test_solver_selects_drop_replica_for_dp_loss_offline():
    runtime = _runtime_dp(4)
    decision = flft.recover(runtime, flft.FaultEvent.loss(2))

    assert decision.ok
    plan = decision.require()
    assert plan.action == "drop_replica"
    assert plan.target_state.mesh.shape == (3,)
    assert any(op.op.startswith("RebuildGroups") for op in plan.ops)
    assert decision.certificate.ok


def test_backend_capabilities_can_force_checkpoint_fallback():
    runtime = _runtime_dp(4)
    policy = flft.recovery(allow=["drop_replica", "restore_checkpoint"])
    caps = FrameworkCapabilities(name="stock-pytorch", survivor_pg_rebuild=False)

    decision = flft.recover(
        runtime,
        flft.FaultEvent.loss(2),
        policy=policy,
        capabilities=caps,
    )

    assert decision.ok
    assert decision.require().action == "restore_checkpoint"
    assert any(
        "survivor_pg_rebuild" in cert.as_record()["checks"][4]["detail"]
        for candidate_id, cert in decision.rejected
        if "drop_replica" in candidate_id
    )


def test_solver_selects_exact_position_pipeline_repartition():
    runtime = _runtime_dp_pp()
    failed = runtime.mesh.devices[5]  # dp=1, pp=1
    policy = flft.recovery(allow=["repartition_stage", "restore_checkpoint"])
    decision = flft.recover(runtime, flft.FaultEvent.loss(failed.id), policy=policy)

    assert decision.ok
    plan = decision.require()
    assert plan.action == "repartition_stage"
    assert plan.target_state.mesh.shape == (2, 3)
    assert plan.metadata["failed_position"] == 1
    assert any(op.op == "RedistributeLayers(drop=1)" for op in plan.ops)


def test_missing_registered_state_source_rejects_pipeline_plan():
    runtime = _runtime_dp_pp()
    runtime = flft.RuntimeState(
        training=runtime.training,
        parallelism=runtime.parallelism,
        regions=(flft.region("params", "params", sources=(flft.source("checkpoint"),)),),
    )
    policy = flft.recovery(allow=["repartition_stage"])

    decision = flft.recover(runtime, flft.FaultEvent.loss(5), policy=policy)

    assert not decision.ok
    assert decision.selected is None
    assert any(
        not cert.ok and any(check.name == "state_available" for check in cert.failures)
        for _, cert in decision.rejected
    )


def test_sharded_axis_uses_checkpoint_until_backend_lowering_exists():
    state = make_state(
        mesh_shape=(2,),
        mesh_dim_names=("tp",),
        mesh_dim_types=(flft.Sharded(),),
        tensors=[small_param(shape=(2048, 2048))],
        placements={("weight", "tp"): flft.Shard(0)},
    )
    runtime = flft.RuntimeState(
        training=state,
        parallelism=flft.parallelism("tp").bind(flft.tensor_parallel("tp")),
        regions=(flft.region("params", "params", sources=(flft.source("checkpoint"),)),),
    )

    decision = flft.recover(runtime, flft.FaultEvent.loss(1))

    assert decision.ok
    assert decision.require().action == "restore_checkpoint"
    assert "live sharded-axis recovery" in decision.require().metadata["reason"]


def test_recovery_session_api_updates_runtime_state():
    runtime = _runtime_dp(3)
    with flft.session(policy=flft.recovery(), state=runtime) as sess:
        with sess.boundary("train_step"):
            pass
        decision = sess.recover(flft.FaultEvent.loss(1))

    assert decision.ok
    assert sess.state is not None
    assert sess.state.mesh.shape == (2,)
