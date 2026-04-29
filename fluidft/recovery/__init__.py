"""Fluid recovery-layout compiler public API."""

import warnings

warnings.warn(
    "fluidft.recovery is deprecated by the Fluid-RLC replacement. "
    "Use top-level fluidft.RecoveryPolicy, fluidft.recover, and fluidft.session.",
    DeprecationWarning,
    stacklevel=2,
)

from fluidft.recovery.certificate import CertificateCheck, RecoveryCertificate
from fluidft.recovery.executor import ExecutionRecord, RecoveryExecutor
from fluidft.recovery.ir import CostEstimate, MigrationPlan, TransitionIROp
from fluidft.recovery.policy import (
    Exact,
    Minimize,
    Preservation,
    RecoveryObjective,
    RecoveryPolicy,
    Recompute,
    Replayable,
    recovery,
)
from fluidft.recovery.realization import (
    CheckpointRealization,
    DataParallelRealization,
    LayoutCandidate,
    PipelineParallelRealization,
    Realization,
    ShardedRealization,
    default_realizations,
)
from fluidft.recovery.session import FluidSession, session
from fluidft.recovery.solver import RecoveryDecision, RecoverySolver, recover
from fluidft.recovery.state import (
    FaultBatch,
    FaultEvent,
    ProcessGroupSpec,
    RuntimeState,
    SourceRef,
    StateRegion,
    region,
    source,
)

__all__ = [
    "CertificateCheck",
    "CheckpointRealization",
    "CostEstimate",
    "DataParallelRealization",
    "Exact",
    "ExecutionRecord",
    "FaultBatch",
    "FaultEvent",
    "FluidSession",
    "LayoutCandidate",
    "MigrationPlan",
    "Minimize",
    "PipelineParallelRealization",
    "Preservation",
    "ProcessGroupSpec",
    "Realization",
    "RecoveryCertificate",
    "RecoveryDecision",
    "RecoveryExecutor",
    "RecoveryObjective",
    "RecoveryPolicy",
    "RecoverySolver",
    "Recompute",
    "Replayable",
    "RuntimeState",
    "ShardedRealization",
    "SourceRef",
    "StateRegion",
    "TransitionIROp",
    "default_realizations",
    "recover",
    "recovery",
    "region",
    "session",
    "source",
]
