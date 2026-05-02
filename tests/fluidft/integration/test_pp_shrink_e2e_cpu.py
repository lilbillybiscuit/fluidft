"""End-to-end PP shrink coverage on CPU.

Validates the wiring that lets the recovery executor take the live PP path:

  1. ``FluidSession.realize(PipelineParallel(...))`` auto-populates
     ``sess._objects["pipeline_runtime"]`` when the realization carries a
     ``layer_factory`` and ``num_layers``.
  2. ``PyTorchBackendAdapter.backend_features`` advertises ``pp_live_repartition``
     and ``pipeline_p2p`` unconditionally.
  3. The executor's MIGRATE_PP_LAYERS handler routes through
     ``adapter.migrate_pp_layers`` (which delegates to
     ``PipelineRuntime.migrate_to``) so the op resolves to ``applied`` —
     not the silent ``recorded`` no-op path that pre-Item-3 code took.
  4. After migration the surviving ranks own a contiguous assignment that
     covers all 16 layers (the dropped stage's layers are handed to neighbors).

The bytes-on-the-wire path is exercised by the existing chaos runner
(``tests/fluidft/chaos/runner_complex_pp.py``) on real GPUs. This test
uses gloo with ``world_size=1`` so the migration is a self-loop (zero
moves), which is enough to prove the dispatch wiring.
"""
from __future__ import annotations

import os
from dataclasses import replace

import pytest

import fluidft as fluid
from fluidft.api.session import FluidSession
from fluidft.backend.pytorch.adapter import PyTorchBackendAdapter
from fluidft.backend.pytorch.pipeline import PipelineRuntime
from fluidft.realization.base import PipelineParallel
from fluidft.runtime.executor import RecoveryPlanExecutor


NUM_LAYERS = 16
H = 8


def _layer_factory(layer_idx: int):
    """Toy layer: a small Linear so each layer has a distinct parameter
    fingerprint without dragging in real attention/MLP code."""
    import torch
    import torch.nn as nn

    g = torch.Generator(device="cpu").manual_seed(2000 + layer_idx)
    layer = nn.Linear(H, H, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.randn(H, H, generator=g) * 0.02)
    return layer


def _pp_state(world_size: int) -> object:
    """A pure-PP layout with `world_size` stages."""
    state = fluid.simple_dp_state(world_size, policy=fluid.RecoveryPolicy())
    mesh = fluid.MeshSpec(
        name="train",
        axes=(fluid.AxisSpec("pp", world_size, min_size=1),),
        device_ids=tuple(state.devices),
    )
    return replace(state, organization=fluid.Organization(meshes={"train": mesh}))


def _make_session_with_pp(world_size: int) -> FluidSession:
    """Build a FluidSession with the PP layout and adapter pre-bound."""
    sess = FluidSession()
    sess.state = _pp_state(world_size)
    sess._objects["world_size"] = world_size
    sess._objects["mesh"] = sess.state.mesh
    sess._objects["backend_adapter"] = PyTorchBackendAdapter(policy=sess.policy, session=sess)
    return sess


def test_backend_features_advertise_pp_unconditionally():
    sess = _make_session_with_pp(world_size=4)
    adapter = sess._objects["backend_adapter"]
    features = adapter.backend_features
    assert "pp_live_repartition" in features
    assert "pipeline_p2p" in features


def test_realize_auto_populates_pipeline_runtime():
    """A PP realization with a layer_factory should leave a PipelineRuntime
    bound at session._objects['pipeline_runtime']."""
    sess = _make_session_with_pp(world_size=4)
    realization = PipelineParallel(
        axis="pp",
        num_layers=NUM_LAYERS,
        layer_factory=_layer_factory,
    )
    sess.realize(realization)
    runtime = sess._objects.get("pipeline_runtime")
    assert isinstance(runtime, PipelineRuntime)
    assert runtime.num_layers == NUM_LAYERS
    assert runtime.pipeline_ranks == (0, 1, 2, 3)
    # Contiguous default assignment: 16 layers / 4 stages = 4 each.
    assert runtime.current_assignment == [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]


def test_realize_skips_when_no_layer_factory():
    """Planner-only PP realizations (no layer_factory) must keep working —
    realize() must not crash and must leave pipeline_runtime unbound."""
    sess = _make_session_with_pp(world_size=4)
    realization = PipelineParallel(axis="pp", num_layers=NUM_LAYERS)
    sess.realize(realization)
    assert sess._objects.get("pipeline_runtime") is None


def test_executor_routes_migrate_pp_layers_through_adapter():
    """When `pipeline_runtime` is bound and the backend exposes
    `migrate_pp_layers`, the executor's MIGRATE_PP_LAYERS handler must
    delegate (status='applied') instead of falling through to 'recorded'.

    Single-rank gloo here keeps the migration a no-op on the wire: the
    point is the dispatch path, not bytes moved.
    """
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_available():
        pytest.skip("torch.distributed is unavailable")
    if hasattr(torch.distributed, "is_gloo_available") and not torch.distributed.is_gloo_available():
        pytest.skip("torch.distributed gloo backend is unavailable")

    import torch.distributed as dist

    # Gloo init for world_size=1 so PipelineRuntime.migrate_to can call
    # `dist.get_rank()`. The migration list will be empty (no owner change
    # when the only rank is a no-op self-mapping) so no send/recv fires.
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29917")
        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("WORLD_SIZE", "1")
        dist.init_process_group(backend="gloo", rank=0, world_size=1)

    try:
        sess = _make_session_with_pp(world_size=1)
        realization = PipelineParallel(
            axis="pp",
            num_layers=NUM_LAYERS,
            layer_factory=_layer_factory,
        )
        sess.realize(realization)
        runtime = sess._objects["pipeline_runtime"]
        assert isinstance(runtime, PipelineRuntime)
        # World size 1 → all 16 layers owned by rank 0.
        assert runtime.current_assignment == [0] * NUM_LAYERS

        # Build a transition op that re-asserts the same assignment (a
        # zero-move migration). The executor must still route it through
        # the adapter delegator and report 'applied'.
        op = fluid.TransitionIROp(
            "migrate-pp-test",
            fluid.OpKind.MIGRATE_PP_LAYERS,
            {"new_assignment": [0] * NUM_LAYERS},
        )

        plan_state = sess.state
        # Prime a minimal plan-like wrapper: the executor's _migrate_pp_layers
        # is exercised directly so we don't need a full RecoveryPlan here.
        executor = RecoveryPlanExecutor(
            session=sess,
            backend=sess._objects["backend_adapter"],
        )
        executed = executor._dispatch(op)
        assert executed.status == "applied", (
            f"expected adapter delegator to apply the op (not 'recorded'); "
            f"got status={executed.status!r} detail={executed.detail!r}"
        )
        assert executed.detail.get("moves") == 0
        assert executed.detail.get("new_assignment") == [0] * NUM_LAYERS
        # Sanity: the runtime's view didn't drift.
        assert runtime.current_assignment == [0] * NUM_LAYERS
        assert plan_state is sess.state  # _dispatch alone doesn't mutate top-level state
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_pipeline_runtime_shrink_assignment_is_contiguous():
    """When a PP stage is dropped, the surviving ranks must own a
    contiguous assignment that still covers every layer."""
    from fluidft.realization.base import _plan_shrink_assignment

    pipeline_ranks = (0, 1, 2, 3)
    initial = [0] * 4 + [1] * 4 + [2] * 4 + [3] * 4
    shrunk = _plan_shrink_assignment(initial, pipeline_ranks, dropped_rank=1)
    # 16 layers / 3 surviving ranks → chunks 6, 5, 5 (extras to earliest).
    assert shrunk == [0] * 6 + [2] * 5 + [3] * 5
    # Every layer is still owned.
    assert len(shrunk) == NUM_LAYERS
    # Dropped rank no longer appears.
    assert 1 not in shrunk
    # Surviving ranks are exactly the surviving set.
    assert set(shrunk) == {0, 2, 3}


def test_executor_records_when_no_runtime_bound():
    """Negative control: without a PipelineRuntime AND without a backend
    that accepts the op, the executor falls back to its default handler.
    With a bound adapter that *can* handle the op (the new path), the
    fallback returns ``skipped`` (not ``recorded``) so callers can tell
    'no runtime' from 'silent stub'."""
    sess = _make_session_with_pp(world_size=4)
    # Adapter is bound but pipeline_runtime is intentionally NOT.
    op = fluid.TransitionIROp(
        "migrate-no-runtime",
        fluid.OpKind.MIGRATE_PP_LAYERS,
        {"new_assignment": [0] * NUM_LAYERS},
    )
    executor = RecoveryPlanExecutor(
        session=sess,
        backend=sess._objects["backend_adapter"],
    )
    executed = executor._dispatch(op)
    # The adapter delegator now reports 'skipped' with a clear reason, which
    # is strictly better than the pre-Item-3 silent 'recorded' fallthrough.
    assert executed.status == "skipped"
    assert "no pipeline_runtime" in str(executed.detail.get("reason", ""))
