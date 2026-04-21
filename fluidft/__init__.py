"""fluidft — Fluid Resilience: a grammar-driven fault-tolerance framework.

See README.md and ../grammar/main.tex for the formal specification.
"""

from fluidft.axes import AxisType, Replicated, Sharded, Staged
from fluidft.boundary import Boundary, Session, Snapshot
from fluidft.cost import CostBreakdown, cost
from fluidft.detector import (
    Detector,
    DetectorConfig,
    EventSource,
    MockEventSource,
    NvrxHeartbeatSource,
    NvrxStragglerSource,
)
from fluidft.events import (
    Degrade,
    Event,
    HealthOK,
    Join,
    Loss,
    NodeLoss,
    Preempt,
    affected_axes,
)
from fluidft.objects import (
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
from fluidft.optimizer import AdamWState, adamw_deviation_bound
from fluidft.optimizer import migrate_opt as migrate_opt_state
from fluidft.launcher import (
    DropRequest,
    JoinRequest,
    LauncherCtx,
    RoleArbiter,
    SparePoolLauncher,
    StopRequest,
)
from fluidft.pg import ReconfigurableProcessGroup
from fluidft.pg_cache import PgCache
from fluidft.pipeline import (
    PipelineRuntime,
    diff_assignments,
    plan_shrink_assignment,
    stage_index_of,
)
from fluidft.planner import Planner
from fluidft.policy import AxisPolicy, BatchMode, Policy, PropagationMode
from fluidft.state import (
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
from fluidft.transitions import (
    Bypass,
    CheckpointFallback,
    DropUnit,
    Grow,
    Rebalance,
    Shrink,
    Swap,
    TransitionResult,
)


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
    "Swap",
    "Bypass",
    "CheckpointFallback",
    "TransitionResult",
    # Policy + planner + cost
    "Policy",
    "AxisPolicy",
    "PropagationMode",
    "BatchMode",
    "Planner",
    "cost",
    "CostBreakdown",
    # Boundary / Session
    "Session",
    "Boundary",
    "Snapshot",
    # Detector
    "Detector",
    "DetectorConfig",
    "EventSource",
    "MockEventSource",
    "NvrxHeartbeatSource",
    "NvrxStragglerSource",
    # Optimizer migration
    "AdamWState",
    "migrate_opt_state",
    "adamw_deviation_bound",
    # PG
    "ReconfigurableProcessGroup",
    "PgCache",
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
    # Helpers
    "init_typed_mesh",
]
