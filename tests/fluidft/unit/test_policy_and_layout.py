from __future__ import annotations

import time
from dataclasses import replace

import pytest

import fluidft as fluid


def test_policy_yaml_and_python_forms_match_handoff(tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text(
        """
policy:
  preserve:
    params: exact
    optimizer: exact
    rng: replayable
    sampler: replayable
    activations: recompute
  allow:
    - rebalance_work
    - bypass_unit
    - restore_checkpoint
  admission:
    mode: bundle
    unit: replica
    bundle_size: 2
  propagation:
    order: [local, scoped, cohort]
    max_fragments: 3
  objective:
    rollback: 9
    recovery_time: 2
  fallback:
    type: latest_committed_checkpoint
"""
    )

    yaml_policy = fluid.RecoveryPolicy.from_yaml(path)
    py_policy = fluid.RecoveryPolicy(
        preserve=[
            fluid.Exact("params"),
            fluid.Exact("optimizer"),
            fluid.Replayable("rng"),
            fluid.Replayable("sampler"),
            fluid.Recompute("activations"),
        ],
        allow=[
            fluid.Allow.RebalanceWork,
            fluid.Allow.BypassUnit,
            fluid.Allow.RestoreCheckpoint,
        ],
        admission=fluid.BundleAdmission(unit="replica", bundle_size=2),
        propagation=fluid.PreferLocalThenScopedThenCohort(max_fragments=3),
        objective=fluid.Minimize(rollback=9, recovery_time=2),
        fallback=fluid.LatestCommittedCheckpoint(),
    )

    assert yaml_policy.allow == py_policy.allow
    assert yaml_policy.preserve["rng"] == py_policy.preserve["rng"]
    assert yaml_policy.admission.mode == py_policy.admission.mode
    assert yaml_policy.admission.bundle_size == 2
    assert yaml_policy.propagation.max_fragments == 3
    assert yaml_policy.objective.rollback == 9


def test_axis_names_are_handles_and_realizations_define_semantics():
    mesh = fluid.MeshSpec("train").axes(dp=fluid.Axis(2), tp=fluid.Axis(4))

    dp = fluid.DataParallel(axis="dp")
    tp = fluid.TensorParallel(axis="tp", placements={"qkv.weight": fluid.Shard(dim=1)})
    pp = fluid.PipelineParallel(axis="pp", microbatches=8)

    assert mesh.shape == (2, 4)
    assert mesh.axis_names == ("dp", "tp")
    assert dp.kind == "data_parallel"
    assert tp.kind == "tensor_parallel"
    assert pp.params["microbatches"] == 8
    assert tp.params["placements"]["qkv.weight"] == fluid.Shard(dim=1)


def test_session_registers_mesh_and_planning_only_realizations():
    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.Reshard, fluid.Allow.RestoreCheckpoint])
    mesh = fluid.MeshSpec("train").axes(dp=fluid.Axis(2), tp=fluid.Axis(4, valid_sizes={1, 2, 4}))

    with fluid.session(policy=policy, state=fluid.simple_dp_state(8, policy=policy)) as sess:
        sess.register_mesh(mesh)
        sess.realize(fluid.TensorParallel(axis="tp", placements={"w": fluid.Shard(dim=0)}))

    assert sess.state is not None
    assert sess.state.mesh.axis_names == ("dp", "tp")
    assert any(spec.kind == "tensor_parallel" for spec in sess.state.realizations)


def test_checkpoint_registry_uses_only_latest_committed_record():
    registry = fluid.CheckpointRegistry(
        (
            fluid.CheckpointRecord("pending-20", "/tmp/pending-20", step=20),
            fluid.CheckpointRecord(
                "committed-10",
                "/tmp/committed-10",
                step=10,
                status=fluid.CheckpointStatus.COMMITTED,
            ),
            fluid.CheckpointRecord(
                "failed-30",
                "/tmp/failed-30",
                step=30,
                status=fluid.CheckpointStatus.FAILED,
            ),
        )
    )

    latest = registry.latest_committed()

    assert latest is not None
    assert latest.id == "committed-10"


def test_pytorch_state_capture_records_regions_and_sources():
    torch = pytest.importorskip("torch")
    model = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.ReLU(), torch.nn.Linear(4, 1))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    policy = fluid.RecoveryPolicy()

    with fluid.session(policy=policy, backend="pytorch") as sess:
        adapter = fluid.PyTorchBackendAdapter(policy=policy, session=sess)
        adapter.prepare_ddp(model=model, optimizer=optimizer, dataset=list(range(16)), batch_size=4)

    assert sess.state is not None
    assert any(region.kind == fluid.RegionKind.PARAM for region in sess.state.regions.values())
    assert "rng.cpu" in sess.state.regions
    assert all(sess.state.sources.for_region(region_id) for region_id in sess.state.regions)


def test_committed_checkpoint_fallback_is_selected_when_live_state_unavailable():
    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.RestoreCheckpoint])
    state = fluid.simple_dp_state(2, policy=policy)
    state = replace(
        state,
        sources=fluid.SourceTable({}),
        checkpoints=fluid.CheckpointRegistry(
            (
                fluid.CheckpointRecord(
                    "ckpt-10",
                    "/tmp/ckpt-10",
                    step=10,
                    status=fluid.CheckpointStatus.COMMITTED,
                ),
            )
        ),
    )

    decision = fluid.recover(state, fluid.ResourceEvent.loss("1"))

    assert decision.ok
    assert decision.plan.action == "restore_checkpoint"
    assert decision.plan.metadata["checkpoint_id"] == "ckpt-10"
    assert decision.plan.certificate.ok


def test_dcp_checkpoint_manager_uses_committed_dcp_restore(tmp_path):
    torch = pytest.importorskip("torch")
    from fluidft.backend.pytorch.dcp import DCPCheckpointManager

    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    for param in model.parameters():
        param.data.fill_(7.0)

    manager = DCPCheckpointManager(tmp_path)
    record = manager.async_save(
        step=3,
        model=model,
        optimizer=optimizer,
        fluid_state={"epoch": 2, "global_step": 3},
    )

    latest = None
    for _ in range(50):
        latest = manager.latest_committed()
        if latest is not None:
            break
        time.sleep(0.1)

    assert latest is not None
    assert latest.id == record.id
    assert (tmp_path / record.id / ".metadata").exists()
    assert (tmp_path / record.id / "fluid_state.json").exists()

    for param in model.parameters():
        param.data.zero_()

    restored = manager.restore(model=model, optimizer=optimizer)

    assert restored.id == record.id
    assert all(float(param.detach().flatten()[0]) == 7.0 for param in model.parameters())
