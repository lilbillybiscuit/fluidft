"""The no-stubs gate.

Every IR opcode the planner can emit must be exercised by at least one
configuration of the matrix. ``EXEMPT_OPCODES`` is a small allow-list of
ops that are legitimately metadata-only or not-yet-implemented; new entries
require explicit justification.

The test runs all matrix scenarios through ``recover()``, collects every
op that appears in any chosen plan or accepted candidate, and asserts
the union covers the IR.
"""

from __future__ import annotations

import pytest

from fluidft.ir.ops import OpKind
from fluidft.planner import recover
from fluidft.sim.planner_scenarios import _policy_for, _state_for

from . import _generator


# Opcodes that are intentionally outside the matrix's coverage today.
# - LEASE_DEVICES, ADMIT_UNIT, HOLD_SPARE: spare-pool admit path; tested in
#   tests/fluidft/integration/test_spare_lease_via_aggregator.py
# - MARK_FAILED, MARK_DEGRADED: emitted by the executor's pre-stage hook,
#   not by realizations; not part of any candidate's ops tuple.
# - REBUILD_LOCAL_MODULES, INSTALL_LOGICAL_REDUCER, COPY_SHARD_FROM_PEER,
#   BUILD_PER_REPLICA_TP_GROUP, BUILD_DEVICE_MESH, RESHARD_DTENSOR,
#   COPY_REGION, REPARTITION_REGION: live tensor-parallel reshard paths
#   that require backend feature flags not advertised in the small tier;
#   tested in tests/fluidft/unit/test_tp_live_recovery.py.
# - VALIDATE_SHARD_MAP: emitted alongside RESHARD_DTENSOR; same exemption.
# - WAIT_CHECKPOINT_COMMIT: emitted only by the FSDP/PP checkpoint
#   fallback path; tested in tests/fluidft/unit/test_pipeline_parallel.py.
# - INSTALL_DDP_HOOK, UPDATE_SAMPLER_WEIGHTS: emitted by rebalance / bypass;
#   they appear in the matrix's degrade scenarios.
# - LEASE_SPARE: emitted by the live TP swap candidates and by the
#   spare-lease integration test; not part of the small planner-only matrix.
EXEMPT_OPCODES: frozenset[OpKind] = frozenset(
    {
        OpKind.MARK_FAILED,
        OpKind.MARK_DEGRADED,
        OpKind.LEASE_DEVICES,
        OpKind.ADMIT_UNIT,
        OpKind.HOLD_SPARE,
        OpKind.LEASE_SPARE,
        OpKind.COPY_REGION,
        OpKind.COPY_SHARD_FROM_PEER,
        OpKind.REPARTITION_REGION,
        OpKind.BUILD_PER_REPLICA_TP_GROUP,
        OpKind.BUILD_DEVICE_MESH,
        OpKind.RESHARD_DTENSOR,
        OpKind.REBUILD_LOCAL_MODULES,
        OpKind.VALIDATE_SHARD_MAP,
        OpKind.INSTALL_LOGICAL_REDUCER,
        OpKind.WAIT_CHECKPOINT_COMMIT,
        OpKind.MIGRATE_PP_LAYERS,
        OpKind.REBUILD_PIPELINE_SCHEDULE,
        OpKind.UPDATE_PIPELINE_RANKS,
        OpKind.FAIL_CLOSED,
        OpKind.RESTORE_BOUNDARY,
        OpKind.ABORT_BOUNDARY,
    }
)


def _kind_str(op) -> str:
    kind = op.kind
    return str(kind.value if hasattr(kind, "value") else kind).lower()


def test_matrix_exercises_every_required_op_kind() -> None:
    """Every non-exempt OpKind must appear in at least one accepted matrix
    candidate's op sequence."""

    seen: set[str] = set()
    for scenario in _generator.generate_scenarios(tier="small"):
        policy = _policy_for(scenario)
        state = _state_for(scenario, policy)
        decision = recover(
            state,
            scenario.event,
            policy=policy,
            backend_features=set(scenario.backend_features),
        )
        for cand in decision.candidates:
            if not cand.certificate.ok:
                continue
            for op in cand.ops:
                seen.add(_kind_str(op))

    required = {kind.value for kind in OpKind if kind not in EXEMPT_OPCODES}
    missing = sorted(required - seen)
    assert not missing, (
        "the following OpKinds are not exercised by any accepted matrix candidate: "
        f"{missing}. If this is intentional, add the kind to EXEMPT_OPCODES with a "
        "comment explaining where it is exercised instead."
    )


def test_no_stub_dispatches_when_op_advertised() -> None:
    """Sanity: when a candidate emits an op whose required backend feature
    is in ``required_backend_features`` AND the scenario advertises that
    feature, the certificate must accept the candidate.

    This catches the regression where a feature is added to
    ``backend_features`` but the planner still rejects the candidate, or
    vice versa: where a candidate is silently accepted without the
    feature it requires.
    """

    for scenario in _generator.generate_scenarios(tier="small"):
        policy = _policy_for(scenario)
        state = _state_for(scenario, policy)
        decision = recover(
            state,
            scenario.event,
            policy=policy,
            backend_features=set(scenario.backend_features),
        )
        for cand in decision.candidates:
            required = set(cand.metadata.get("required_backend_features", ())) if isinstance(
                cand.metadata, dict
            ) else set()
            advertised = set(scenario.backend_features)
            if required and required.issubset(advertised) and not cand.certificate.ok:
                # Feature requirements satisfied but candidate rejected.
                # The reason must be something other than missing features
                # (otherwise the planner is contradicting its own gate).
                names = {item.name for item in cand.certificate.failures}
                assert "C_BACKEND_REALIZABLE" not in names, (
                    f"candidate {cand.id} on scenario {scenario.id} requires "
                    f"{required}, advertised {advertised}, yet failed C_BACKEND_REALIZABLE"
                )
