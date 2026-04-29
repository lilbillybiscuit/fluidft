"""
fluidft.compute -- Layer 1 + Layer 3 of the Transition Calculus.

Framework-neutral specification code: typed placement algebra, validity
invariants C1-C5, the seven transitions, the planner and cost model,
the migration rules. Nothing in this package may import torch or jax
at runtime; the module boundary is enforced by the CI lint.

See grammar/main.tex, Sections "Layer 1 -- Placement Algebra" and
"Layer 3 -- Transition Grammar".
"""

import warnings

warnings.warn(
    "fluidft.compute is deprecated by the Fluid-RLC replacement. "
    "Use the top-level fluidft LayoutState/RecoveryPolicy/session/recover API.",
    DeprecationWarning,
    stacklevel=2,
)

from fluidft.compute.objects import (
    Device,
    DeviceSet,
    DeviceState,
    TensorMeta,
    Placement,
    Shard,
    Replicate,
    Partial,
    TypedDeviceMesh,
    Axis,
    Layout,
    Scope,
)
from fluidft.compute.parallelism import (
    AxisBinding,
    AxisRole,
    ParallelismSpec,
    context_parallel,
    custom_parallel,
    data_parallel,
    parallelism,
    pipeline_parallel,
    tensor_parallel,
)
from fluidft.compute.axes import Replicated, Sharded, Staged
from fluidft.compute.state import (
    TrainingState,
    OptimizerStateMeta,
    validate,
    check_C1,
    check_C2,
    check_C3,
    check_C4,
    check_C5,
)
from fluidft.compute.transitions import (
    Shrink,
    Grow,
    DropUnit,
    Rebalance,
    RepartitionStage,
    Swap,
    Bypass,
    CheckpointFallback,
    TransitionResult,
)
from fluidft.compute.planner import Planner
from fluidft.compute.policy import Policy, AxisPolicy
from fluidft.compute.syntax import (
    RecoveryRule,
    TransitionExpr,
    admit_spares,
    checkpoint_fallback,
    drop_node,
    drop_unit,
    drain_pipeline,
    expr,
    grow,
    on,
    park_spares,
    rebuild_schedule,
    rebuild_groups,
    repartition_stage,
    restore_stage,
    swap,
)
from fluidft.compute.cost import cost
from fluidft.compute.optimizer import migrate_opt

__all__ = [
    "Device",
    "DeviceSet",
    "DeviceState",
    "TensorMeta",
    "Placement",
    "Shard",
    "Replicate",
    "Partial",
    "TypedDeviceMesh",
    "Axis",
    "Layout",
    "Scope",
    "AxisBinding",
    "AxisRole",
    "ParallelismSpec",
    "context_parallel",
    "custom_parallel",
    "data_parallel",
    "parallelism",
    "pipeline_parallel",
    "tensor_parallel",
    "Replicated",
    "Sharded",
    "Staged",
    "TrainingState",
    "OptimizerStateMeta",
    "validate",
    "check_C1",
    "check_C2",
    "check_C3",
    "check_C4",
    "check_C5",
    "Shrink",
    "Grow",
    "DropUnit",
    "Rebalance",
    "RepartitionStage",
    "Swap",
    "Bypass",
    "CheckpointFallback",
    "TransitionResult",
    "Planner",
    "Policy",
    "AxisPolicy",
    "RecoveryRule",
    "TransitionExpr",
    "admit_spares",
    "checkpoint_fallback",
    "drop_node",
    "drop_unit",
    "drain_pipeline",
    "expr",
    "grow",
    "on",
    "park_spares",
    "rebuild_schedule",
    "rebuild_groups",
    "repartition_stage",
    "restore_stage",
    "swap",
    "cost",
    "migrate_opt",
]
