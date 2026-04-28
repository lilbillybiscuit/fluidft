"""TrainingState + validity checks C1..C5 (grammar §3).

A TrainingState is the static object that the planner reasons about. Its
correctness is captured by the C1..C5 conditions; planner-emitted transitions
must produce TrainingStates that satisfy all five.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from fluidft.compute.axes import Replicated, Staged
from fluidft.compute.objects import (
    Device,
    Layout,
    Replicate,
    Shard,
    TensorMeta,
    TypedDeviceMesh,
)


@dataclass
class OptimizerStateMeta:
    """Per-parameter optimizer state metadata (grammar Definition 2.7).

    AdamW: {m, v, step}. We carry placement-mirror layouts (must match the
    parameter's pi) and the step counter. Storage of the actual tensors lives
    elsewhere (see fluidft.compute.optimizer).
    """

    fqn: str  # parameter fqn
    m_placement: dict[str, object] = field(default_factory=dict)  # axis_name -> Placement
    v_placement: dict[str, object] = field(default_factory=dict)
    step: int = 0


@dataclass
class TrainingState:
    """Grammar Definition 3.1.

    .. math:: \\St = (\\D,\\; \\C,\\; \\T,\\; \\Lo,\\; \\Oh,\\; \\P)

    where:

    - ``D`` is the device set (``self.devices``),
    - ``C`` is the computation graph (``self.computation_graph``); recovery
      transitions do not mutate ``C`` itself, but ``C`` participates in layout
      derivation after a mesh change so it belongs in the state tuple,
    - ``T`` is the set of tensors (``self.tensors``),
    - ``L`` is the layout (``self.layout``); ``self.mesh`` is exposed as a
      convenience equal to ``self.layout.mesh``,
    - ``O`` is the optimizer state (``self.optimizer_state``),
    - ``P`` (policies) is held by ``Session``, not here, since it is global
      and rarely changes.

    The ``computation_graph`` field is intentionally typed as ``Any`` and
    defaults to ``None``: it is opaque to the planner, which never inspects
    it. Concrete implementations may pass an ``fx.GraphModule``, an
    ``inductor`` graph, or a list of high-level operators.
    """

    devices: list[Device]
    mesh: TypedDeviceMesh
    tensors: list[TensorMeta]
    layout: Layout
    optimizer_state: dict[str, OptimizerStateMeta] = field(default_factory=dict)
    micro_batch_size: int = 1  # for C2 evaluation

    # Optional tunable: layer memory cost per Staged unit (used by C2).
    layer_mem_bytes: int = 0

    # Computation graph (grammar's ``C``). Opaque to the planner. The default
    # is ``None`` so existing call sites that pre-date the C re-introduction
    # continue to work; production callers (graph-aware schedulers, DTensor
    # compile pipelines) can attach a graph here without changing any planner
    # logic.
    computation_graph: Optional[Any] = None

    def __post_init__(self) -> None:
        # Defensive: ensure layout.mesh and self.mesh refer to the same object.
        if self.layout.mesh is not self.mesh:
            raise ValueError(
                "TrainingState.layout.mesh must be the same object as TrainingState.mesh"
            )


# -----------------------------------------------------------------------------
# Validity checks
# -----------------------------------------------------------------------------


@dataclass
class ValidityResult:
    """Result of running C1..C5 against a TrainingState."""

    ok: bool
    failures: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.ok

    def reason(self) -> str:
        if self.ok:
            return "OK"
        return "; ".join(self.failures)


def _is_shard(p) -> bool:
    return isinstance(p, Shard)


def _is_replicate(p) -> bool:
    return isinstance(p, Replicate)


def check_C1(state: TrainingState) -> Optional[str]:
    """C1: Shard divisibility (rectangular and heterogeneous forms).

    Rectangular form (grammar §3, C1, first equation):

    .. math::
       \\forall t,\\; \\forall a:\\;
       \\pi(t, a) = \\ttt{Shard}(\\mathit{dim}) \\implies
       a.\\mathit{size} \\mid \\mathit{shape}(t)[\\mathit{dim}]

    Heterogeneous form (grammar §3, C1, second equation):

    .. math::
       \\forall t,\\; \\forall a,\\; \\forall \\mathit{subgroup}\\; g:\\;
       \\pi_g(t, a) = \\ttt{Shard}(\\mathit{dim}) \\implies
       |g|_a \\mid \\mathit{shape}(t)[\\mathit{dim}]

    For a rectangular mesh we check the single global axis size; for a
    heterogeneous mesh we additionally walk every subgroup and verify
    divisibility against its *local* size on each axis.
    """
    # Rectangular form (always applies; for a heterogeneous mesh the outer
    # axis sizes are conservative upper bounds and per-subgroup sizes refine
    # them below).
    if state.mesh.is_rectangular:
        for t in state.tensors:
            for axis in state.mesh.axes:
                p = state.layout.placement(t.fqn, axis.name)
                if _is_shard(p):
                    if t.shape[p.dim] % axis.size != 0:
                        return (
                            f"C1: tensor {t.fqn} sharded on axis {axis.name} (size {axis.size}) "
                            f"along dim {p.dim} of shape {t.shape}; not divisible"
                        )
        return None

    # Heterogeneous form: each subgroup's local size must divide.
    for t in state.tensors:
        for axis in state.mesh.axes:
            p = state.layout.placement(t.fqn, axis.name)
            if not _is_shard(p):
                continue
            for sg_idx, sg in enumerate(state.mesh.subgroups):
                local = sg.axis_sizes.get(axis.name)
                if local is None:
                    return (
                        f"C1: subgroup {sg_idx} is missing size for axis "
                        f"{axis.name!r} (heterogeneous mesh)"
                    )
                if t.shape[p.dim] % local != 0:
                    return (
                        f"C1 (heterogeneous): tensor {t.fqn} sharded on axis "
                        f"{axis.name} along dim {p.dim} of shape {t.shape}; "
                        f"subgroup {sg_idx} local size {local} does not divide"
                    )
    return None


def _bytes_for_dtype(dtype: str) -> int:
    return {
        "float16": 2,
        "fp16": 2,
        "bf16": 2,
        "bfloat16": 2,
        "float32": 4,
        "fp32": 4,
        "float64": 8,
        "fp64": 8,
        "int8": 1,
        "int32": 4,
        "int64": 8,
    }.get(dtype, 4)


def _per_device_bytes(t: TensorMeta, state: TrainingState) -> int:
    """Bytes of `t` that land on a single device under the current layout.

    For each axis: if Shard, divide shape[dim] by axis.size; if Replicate or
    Partial, no division. Final = numel/prod(shard divisors) * bytes_per_elem.
    """
    numel = t.numel()
    bytes_per = _bytes_for_dtype(t.dtype)
    divisor = 1
    for axis in state.mesh.axes:
        p = state.layout.placement(t.fqn, axis.name)
        if _is_shard(p):
            divisor *= axis.size
    return (numel // divisor) * bytes_per


def check_C2(state: TrainingState) -> Optional[str]:
    """C2: Memory feasibility.

    For each device d:
        mem_params(d) + mem_opt(d) + mem_act_peak(d) <= mem(d)

    We compute mem_params/opt by summing per-device tensor bytes for tensors
    of role=='parameter'/'buffer'; opt is 2x params (m and v). Activation peak
    is approximated by `state.micro_batch_size * activation_factor`, but since
    we don't know the activation graph here, we accept a per-tensor activation
    estimate or default to 0 and flag this as a known approximation.

    For the planner, what matters most is the *parameter+optimizer* fit; the
    activation term is a correction that downstream callers (e.g., the example
    scripts that know their model architecture) can pass via micro_batch_size
    and a side estimator.
    """
    # Group tensors per device. Devices that aren't in the mesh contribute 0.
    mesh_devices = set(state.mesh.devices)
    for d in state.devices:
        if d not in mesh_devices:
            continue
        params_bytes = 0
        for t in state.tensors:
            if t.role in ("parameter", "buffer"):
                params_bytes += _per_device_bytes(t, state)
        # AdamW: m and v, same dtype as param (typically fp32 master copy in
        # mixed precision; we ignore that subtlety here).
        opt_bytes = 0
        for t in state.tensors:
            if t.role == "parameter" and t.fqn in state.optimizer_state:
                opt_bytes += 2 * _per_device_bytes(t, state)
        # Activation estimate: per device, scale linearly with micro_batch_size.
        # We use a placeholder factor: zero unless caller passed an act_estimator.
        act_bytes = getattr(state, "_act_bytes_per_device", 0) * state.micro_batch_size
        total = params_bytes + opt_bytes + act_bytes
        # device.mem is in bytes (we accept any unit, caller is consistent).
        budget = int(d.mem)
        if total > budget:
            return (
                f"C2: device {d.id} requires {total} bytes "
                f"(params={params_bytes}, opt={opt_bytes}, act={act_bytes}) "
                f"> capacity {budget}"
            )
    return None


def check_C3(state: TrainingState) -> Optional[str]:
    """C3: Liveness.

    Every device in the mesh is in state ACTIVE or DEGRADED.
    """
    for d in state.mesh.devices:
        if not d.is_live():
            return f"C3: device {d.id} in mesh has state {d.state.value} (must be active or degraded)"
    return None


def check_C4(state: TrainingState) -> Optional[str]:
    """C4: Optimizer coherence.

    Every parameter has optimizer state, and m and v share the parameter's
    placement on every axis.
    """
    for t in state.tensors:
        if t.role != "parameter":
            continue
        opt = state.optimizer_state.get(t.fqn)
        if opt is None:
            return f"C4: parameter {t.fqn} has no optimizer state"
        for axis in state.mesh.axes:
            p_param = state.layout.placement(t.fqn, axis.name)
            p_m = opt.m_placement.get(axis.name, Replicate())
            p_v = opt.v_placement.get(axis.name, Replicate())
            if p_m != p_param:
                return (
                    f"C4: parameter {t.fqn} placement {p_param!r} on axis {axis.name} "
                    f"!= m placement {p_m!r}"
                )
            if p_v != p_param:
                return (
                    f"C4: parameter {t.fqn} placement {p_param!r} on axis {axis.name} "
                    f"!= v placement {p_v!r}"
                )
    return None


def check_C5(state: TrainingState) -> Optional[str]:
    """C5: Type-placement consistency.

    For every (tensor, axis):
      - if axis.type is Replicated: placement must be Replicate
      - if axis.type is Staged: placement must be Replicate
      - if axis.type is Sharded: placement may be Shard or Replicate (no constraint)
    """
    for t in state.tensors:
        if t.role != "parameter":
            continue
        for axis in state.mesh.axes:
            p = state.layout.placement(t.fqn, axis.name)
            if isinstance(axis.type, Replicated) and not _is_replicate(p):
                return (
                    f"C5: tensor {t.fqn} on Replicated axis {axis.name} has "
                    f"placement {p!r}; must be Replicate"
                )
            if isinstance(axis.type, Staged) and not _is_replicate(p):
                return (
                    f"C5: tensor {t.fqn} on Staged axis {axis.name} has "
                    f"placement {p!r}; must be Replicate"
                )
    return None


def validate(state: TrainingState) -> ValidityResult:
    """Run all five validity checks. Returns a ValidityResult."""
    failures: list[str] = []
    for check in (check_C1, check_C2, check_C3, check_C4, check_C5):
        msg = check(state)
        if msg is not None:
            failures.append(msg)
    return ValidityResult(ok=not failures, failures=failures)


def check_post_transition(
    state: TrainingState,
    new_micro_batch_size: Optional[int] = None,
) -> ValidityResult:
    """Re-check validity in the post-transition state.

    If `new_micro_batch_size` is given, evaluate C2 against it (per the grammar
    note in §4.1 / §3 about FixedGlobal batch policy).
    """
    if new_micro_batch_size is not None:
        # Build a shallow copy with the new batch size. We mutate a copy rather
        # than the caller's state.
        from copy import copy

        state = copy(state)
        state.micro_batch_size = new_micro_batch_size
    return validate(state)


__all__ = [
    "OptimizerStateMeta",
    "TrainingState",
    "ValidityResult",
    "check_C1",
    "check_C2",
    "check_C3",
    "check_C4",
    "check_C5",
    "validate",
    "check_post_transition",
]
