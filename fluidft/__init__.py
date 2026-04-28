"""fluidft --- a reference implementation of the Transition Calculus.

The Transition Calculus (see ``grammar/main.tex``) is a framework-neutral
specification for fault-tolerant distributed training, organised as four
layers: Placement Algebra (L1), Observation (L2), Transition Grammar (L3),
and Execution Backend (L4). Each layer has its own Python sub-package:

  fluidft.compute   -- L1 + L3: framework-neutral specification
  fluidft.observe   -- L2: observation (events, detector, boundaries)
  fluidft.backend   -- L4: execution backends (torch, jax, sim)

The top-level ``fluidft`` module is a convenience aggregator that
re-exports commonly-used symbols from each sub-package. Users who need a
torch-free import surface (for example, to run the simulation backend on
CPU, or to test the specification in isolation) should import the
specific sub-packages directly:

  import fluidft.compute as flft   # Layers 1+3, no torch required
  import fluidft.observe           # Layer 2, no torch required
  from fluidft.backend.sim import SimulationBackend  # CPU-only backend

If PyTorch is importable, this module additionally re-exports the
PyTorch backend's session, launcher, and pipeline runtime.
"""

# ----- L1 + L3: framework-neutral compute layer -------------------------
from fluidft.compute.axes import AxisType, Replicated, Sharded, Staged
from fluidft.compute.cost import CostBreakdown, cost
from fluidft.compute.objects import (
    COHORT,
    Axis,
    Device,
    DeviceSet,
    DeviceState,
    Layout,
    Link,
    Local,
    Partial,
    Replicate,
    Scope,
    Scoped,
    Shard,
    ShapeMode,
    Subgroup,
    TensorMeta,
    TypedDeviceMesh,
)
from fluidft.compute.optimizer import AdamWState, adamw_deviation_bound
from fluidft.compute.optimizer import migrate_opt as migrate_opt_state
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
from fluidft.compute.planner import Planner
from fluidft.compute.policy import AxisPolicy, BatchMode, Policy, PropagationMode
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
from fluidft.compute.state import (
    OptimizerStateMeta,
    TrainingState,
    ValidityResult,
    check_C1,
    check_C2,
    check_C3,
    check_C4,
    check_C5,
    check_post_transition,
    validate,
)
from fluidft.compute.transitions import (
    Bypass,
    CheckpointFallback,
    DropUnit,
    Grow,
    Rebalance,
    RepartitionStage,
    Shrink,
    Swap,
    TransitionResult,
)
from fluidft.recovery import (
    CostEstimate,
    DataParallelRealization,
    Exact,
    FaultBatch,
    FaultEvent,
    FluidSession,
    LayoutCandidate,
    MigrationPlan,
    Minimize,
    PipelineParallelRealization,
    Preservation,
    ProcessGroupSpec,
    Realization,
    RecoveryCertificate,
    RecoveryDecision,
    RecoveryExecutor,
    RecoveryObjective,
    RecoveryPolicy,
    RecoverySolver,
    Recompute,
    Replayable,
    RuntimeState,
    ShardedRealization,
    SourceRef,
    StateRegion,
    TransitionIROp,
    default_realizations,
    recover,
    recovery,
    region,
    session,
    source,
)

# ----- L2: observation --------------------------------------------------
from fluidft.observe.boundary import Boundary, Session, Snapshot
from fluidft.observe.planning import (
    TransitionDecision,
    device_by_id,
    loss_event_for_device_id,
    plan_losses,
    plan_event,
    plan_loss_for_device_id,
)
from fluidft.observe.detector import (
    Detector,
    DetectorConfig,
    EventSource,
    MockEventSource,
    NvrxHeartbeatSource,
    NvrxStragglerSource,
)
from fluidft.observe.events import (
    Degrade,
    Event,
    HealthOK,
    Join,
    Loss,
    NodeLoss,
    Preempt,
    affected_axes,
)
from fluidft.control import ControlClient

# ----- L4: Backend ABC (framework-neutral interface) --------------------
from fluidft.backend.base import Backend, BackendOp

# ----- L4: PyTorch reference backend (optional) -------------------------
# Guarded import: the top-level fluidft package is importable in
# torch-free environments. Users who need the PyTorch backend's symbols
# should install torch; those symbols are also directly importable from
# fluidft.backend.torch.* once torch is installed.
try:
    from fluidft.backend.torch.launcher import (
        DropRequest,
        JoinRequest,
        LauncherCtx,
        RoleArbiter,
        SparePoolLauncher,
        StopRequest,
    )
    from fluidft.backend.torch.fluid_ddp import FluidDDP
    from fluidft.backend.torch.pg import ReconfigurableProcessGroup
    from fluidft.backend.torch.pg_cache import PgCache
    from fluidft.backend.torch.pipeline import (
        PipelineRuntime,
        diff_assignments,
        plan_shrink_assignment,
        stage_index_of,
    )
    from fluidft.backend.torch.ops import (
        gather_sharded_state,
        apply_sharded_state,
    )
    _TORCH_BACKEND_AVAILABLE = True
except ImportError:
    _TORCH_BACKEND_AVAILABLE = False


def init_typed_mesh(
    device_type: str,
    mesh_shape,
    mesh_dim_names,
    mesh_dim_types,
    *,
    devices=None,
):
    """Create a TypedDeviceMesh, initializing the underlying torch DeviceMesh
    if PyTorch is available and a process group is initialized.

    `devices`: optional list of fluidft.Device, in row-major mesh order. If
    None, devices are synthesized from local CUDA visibility (one per rank).
    """
    if len(mesh_shape) != len(mesh_dim_names) or len(mesh_shape) != len(mesh_dim_types):
        raise ValueError("mesh_shape, mesh_dim_names, mesh_dim_types must have same length")
    n = 1
    for s in mesh_shape:
        n *= s

    if devices is None:
        # Default synth: one Device per rank, no topology info.
        devices = [
            Device(
                id=i,
                type=device_type,
                mem=15 * (1024 ** 3),  # T4 default
                flops=8.1e12,
                node_id=0,
            )
            for i in range(n)
        ]
    if len(devices) != n:
        raise ValueError(f"need {n} devices for shape {mesh_shape}, got {len(devices)}")

    axes = [
        Axis(name=name, size=size, type=t)
        for name, size, t in zip(mesh_dim_names, mesh_shape, mesh_dim_types)
    ]

    torch_mesh = None
    try:
        import torch.distributed as dist
        from torch.distributed.device_mesh import init_device_mesh, DeviceMesh
    except ImportError:
        return TypedDeviceMesh(devices=list(devices), axes=axes, _torch_mesh=None)

    # Hard requirements: both fluidft PyTorch patches must be applied to the
    # currently-imported torch. We refuse to fall back silently because the
    # planner relies on first-class axis-type metadata (patch 0001) and the
    # cross-mesh redistribute hook (patch 0002). A silent fallback would
    # produce numerically wrong recovery results without anyone noticing.
    import inspect as _inspect
    if "mesh_dim_types" not in _inspect.signature(init_device_mesh).parameters:
        raise RuntimeError(
            "fluidft requires PyTorch patch "
            "fluidft/patches/0001-devicemesh-axis-types.patch to be applied "
            "to the active torch install. The current "
            f"torch.distributed.device_mesh.init_device_mesh ({_inspect.getsourcefile(init_device_mesh)}) "
            "does not accept the `mesh_dim_types` kwarg. Apply the patch to "
            "the installed wheel and retry; do not fall back."
        )
    if not hasattr(DeviceMesh, "mesh_dim_types") or not hasattr(DeviceMesh, "axis_types"):
        raise RuntimeError(
            "fluidft requires PyTorch patch "
            "fluidft/patches/0001-devicemesh-axis-types.patch (DeviceMesh "
            "properties `mesh_dim_types`/`axis_types`) to be applied. The "
            "active DeviceMesh is missing these properties."
        )
    try:
        from torch.distributed.tensor import _redistribute as _r
    except ImportError as e:
        raise RuntimeError(
            "fluidft requires torch.distributed.tensor._redistribute to be "
            f"importable; got {e!r}."
        ) from e
    if not hasattr(_r, "_fluidft_cross_mesh_redistribute"):
        raise RuntimeError(
            "fluidft requires PyTorch patch "
            "fluidft/patches/0002-cross-mesh-redistribute.patch to be applied "
            "to the active torch install. The cross-mesh redistribute hook "
            "(`_fluidft_cross_mesh_redistribute`) is missing from "
            f"{_inspect.getsourcefile(_r)}."
        )

    if dist.is_available() and dist.is_initialized():
        # Translate fluidft.AxisType instances into torch's lowercase
        # string vocabulary ("replicated"/"sharded"/"staged").
        torch_dim_types = tuple(t.name.lower() for t in mesh_dim_types)
        torch_mesh = init_device_mesh(
            device_type,
            mesh_shape,
            mesh_dim_names=tuple(mesh_dim_names),
            mesh_dim_types=torch_dim_types,
        )

    return TypedDeviceMesh(devices=list(devices), axes=axes, _torch_mesh=torch_mesh)


__version__ = "0.1.0"

__all__ = [
    # Objects
    "Device",
    "DeviceSet",
    "DeviceState",
    "Link",
    "Shard",
    "Replicate",
    "Partial",
    "TensorMeta",
    "Axis",
    "TypedDeviceMesh",
    "Layout",
    "Subgroup",
    "ShapeMode",
    "Scope",
    "COHORT",
    "Local",
    "Scoped",
    # Parallelism bindings
    "AxisBinding",
    "AxisRole",
    "ParallelismSpec",
    "context_parallel",
    "custom_parallel",
    "data_parallel",
    "parallelism",
    "pipeline_parallel",
    "tensor_parallel",
    # Axes
    "AxisType",
    "Replicated",
    "Sharded",
    "Staged",
    # State and validity
    "TrainingState",
    "OptimizerStateMeta",
    "ValidityResult",
    "validate",
    "check_C1",
    "check_C2",
    "check_C3",
    "check_C4",
    "check_C5",
    "check_post_transition",
    # Events
    "Event",
    "Loss",
    "NodeLoss",
    "Degrade",
    "Join",
    "Preempt",
    "HealthOK",
    "affected_axes",
    # Transitions
    "Shrink",
    "Grow",
    "DropUnit",
    "Rebalance",
    "RepartitionStage",
    "Swap",
    "Bypass",
    "CheckpointFallback",
    "TransitionResult",
    # Recovery-layout compiler
    "CostEstimate",
    "DataParallelRealization",
    "Exact",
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
    # Policy + planner + cost
    "Policy",
    "AxisPolicy",
    "PropagationMode",
    "BatchMode",
    "Planner",
    "cost",
    "CostBreakdown",
    # Declarative recovery syntax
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
    # Boundary / Session
    "Session",
    "Boundary",
    "Snapshot",
    "TransitionDecision",
    "device_by_id",
    "loss_event_for_device_id",
    "plan_losses",
    "plan_event",
    "plan_loss_for_device_id",
    # Detector
    "Detector",
    "DetectorConfig",
    "EventSource",
    "MockEventSource",
    "NvrxHeartbeatSource",
    "NvrxStragglerSource",
    # Control plane
    "ControlClient",
    # Optimizer migration
    "AdamWState",
    "migrate_opt_state",
    "adamw_deviation_bound",
    # PG
    "ReconfigurableProcessGroup",
    "PgCache",
    "FluidDDP",
    # Elastic launcher
    "SparePoolLauncher",
    "LauncherCtx",
    "RoleArbiter",
    "JoinRequest",
    "DropRequest",
    "StopRequest",
    # Pipeline runtime
    "PipelineRuntime",
    "diff_assignments",
    "plan_shrink_assignment",
    "stage_index_of",
    # Tagged-param shrink helpers (for models that hand-roll TP with
    # `_fluidft_shard_axis` attributes on nn.Parameter, instead of DTensor)
    "gather_sharded_state",
    "apply_sharded_state",
    # Helpers
    "init_typed_mesh",
]
