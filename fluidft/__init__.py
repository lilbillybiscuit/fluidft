"""Fluid-RLC / FluidFT public API.

Fluid-RLC is a recovery-layout compiler for distributed ML. It is a
control-plane library plus planner plus PyTorch backend, not a replacement
training framework. The central object is ``LayoutState``: device graph,
mesh/organization, parallelism realizations, state regions, ownership/sources,
process groups, checkpoints, policy, and epoch.

The v0.1 executable backend focuses on PyTorch DP/FSDP-style recovery,
weighted rebalancing, and checkpoint restore. TP/PP/CP/EP realizations are
registered and planned, but complex live reshapes lower to checkpoint restore
unless a backend explicitly advertises support.
"""

from fluidft.api.boundary import Boundary, BoundarySnapshot
from fluidft.api.policy import (
    AdmissionMode,
    AdmissionPolicy,
    Allow,
    BundleAdmission,
    Exact,
    FallbackPolicy,
    LatestCommittedCheckpoint,
    Minimize,
    ObjectiveWeights,
    PreferLocalThenScopedThenCohort,
    Preservation,
    PreservationMode,
    PropagationMode,
    PropagationPolicy,
    Recompute,
    RecoveryPolicy,
    RepairKind,
    Replayable,
)
from fluidft.api.session import FluidSession, session
from fluidft.backend.pytorch import (
    DCPCheckpointManager,
    FluidDistributedSampler,
    PyTorchBackendAdapter,
    WeightedDDPState,
    install_weighted_hook,
    weighted_allreduce_hook,
)
from fluidft.core.certificates import Certificate, CertificateItem
from fluidft.core.state import (
    Axis,
    AxisCollection,
    AxisSpec,
    CheckpointRecord,
    CheckpointRegistry,
    CheckpointStatus,
    Degraded,
    Device,
    DeviceState,
    EventKind,
    LayoutState,
    MeshSpec,
    Organization,
    OwnershipTable,
    Partial,
    ProcessGroupRegistry,
    ProcessGroupSpec,
    RealizationSpec,
    RecoverySource,
    Replicate,
    RegionKind,
    ResourceEvent,
    SourceTable,
    Shard,
    StateRegion,
    StorageRef,
    TopologyGraph,
    simple_dp_state,
)
from fluidft.ir import CostEstimate, OpKind, PlanState, RecoveryPlan, TransitionIROp
from fluidft.planner import RecoveryDecision, RecoverySolver, canonicalize_events, recover
from fluidft.realization import (
    ContextParallel,
    DataParallel,
    ExpertParallel,
    PipelineParallel,
    TensorParallel,
)
from fluidft.runtime import Coordinator, Heartbeat
from fluidft.sim import fake_dp_cluster


DataParallelRealization = DataParallel
RecoveryCertificate = Certificate
RecoveryObjective = ObjectiveWeights
RuntimeState = LayoutState
FaultEvent = ResourceEvent

_LEGACY_ALIASES = {
    "Axis": "fluidft.compute.objects",
    "TypedDeviceMesh": "fluidft.compute.objects",
    "Layout": "fluidft.compute.objects",
    "Scope": "fluidft.compute.objects",
    "Shrink": "fluidft.compute.transitions",
    "Grow": "fluidft.compute.transitions",
    "DropUnit": "fluidft.compute.transitions",
    "Rebalance": "fluidft.compute.transitions",
    "RepartitionStage": "fluidft.compute.transitions",
    "Swap": "fluidft.compute.transitions",
    "Bypass": "fluidft.compute.transitions",
    "CheckpointFallback": "fluidft.compute.transitions",
    "Policy": "fluidft.compute.policy",
    "AxisPolicy": "fluidft.compute.policy",
}


def __getattr__(name: str):
    if name in _LEGACY_ALIASES:
        import importlib
        import warnings

        warnings.warn(
            f"fluidft.{name} is a deprecated compatibility alias; use the Fluid-RLC "
            "top-level policy/session/recover API for new code.",
            DeprecationWarning,
            stacklevel=2,
        )
        module = importlib.import_module(_LEGACY_ALIASES[name])
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(name)


__all__ = [
    "AdmissionMode",
    "AdmissionPolicy",
    "Allow",
    "Axis",
    "AxisCollection",
    "AxisSpec",
    "Boundary",
    "BoundarySnapshot",
    "BundleAdmission",
    "Certificate",
    "CertificateItem",
    "CheckpointRecord",
    "CheckpointRegistry",
    "CheckpointStatus",
    "ContextParallel",
    "Coordinator",
    "CostEstimate",
    "DCPCheckpointManager",
    "DataParallel",
    "DataParallelRealization",
    "Degraded",
    "Device",
    "DeviceState",
    "EventKind",
    "Exact",
    "ExpertParallel",
    "FallbackPolicy",
    "FaultEvent",
    "FluidDistributedSampler",
    "FluidSession",
    "Heartbeat",
    "LatestCommittedCheckpoint",
    "LayoutState",
    "MeshSpec",
    "Minimize",
    "ObjectiveWeights",
    "OpKind",
    "Organization",
    "OwnershipTable",
    "Partial",
    "PipelineParallel",
    "PlanState",
    "PreferLocalThenScopedThenCohort",
    "Preservation",
    "PreservationMode",
    "ProcessGroupRegistry",
    "ProcessGroupSpec",
    "PropagationMode",
    "PropagationPolicy",
    "PyTorchBackendAdapter",
    "RealizationSpec",
    "Recompute",
    "RecoveryCertificate",
    "RecoveryDecision",
    "RecoveryObjective",
    "RecoveryPlan",
    "RecoveryPolicy",
    "RecoverySolver",
    "RecoverySource",
    "Replicate",
    "RegionKind",
    "RepairKind",
    "Replayable",
    "ResourceEvent",
    "RuntimeState",
    "SourceTable",
    "Shard",
    "StateRegion",
    "StorageRef",
    "TensorParallel",
    "TopologyGraph",
    "TransitionIROp",
    "WeightedDDPState",
    "canonicalize_events",
    "fake_dp_cluster",
    "install_weighted_hook",
    "recover",
    "session",
    "simple_dp_state",
    "weighted_allreduce_hook",
]
