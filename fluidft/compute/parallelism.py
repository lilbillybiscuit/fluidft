"""Declarative bindings from mesh axes to concrete parallel runtimes.

Axis names alone are only coordinates in a product space.  A mesh axis named
``"pp"`` does not automatically apply pipeline parallelism; the user or
launcher must bind that axis to a runtime implementation and state policy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence


AxisRole = Literal[
    "data",
    "tensor",
    "pipeline",
    "context",
    "expert",
    "custom",
]


@dataclass(frozen=True)
class AxisBinding:
    """Runtime meaning attached to one mesh axis."""

    axis: str
    role: AxisRole
    implementation: str
    applies_to: tuple[str, ...] = ()
    state_policy: str = "preserve"
    schedule: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def as_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "axis": self.axis,
            "role": self.role,
            "implementation": self.implementation,
            "applies_to": list(self.applies_to),
            "state_policy": self.state_policy,
        }
        if self.schedule is not None:
            record["schedule"] = self.schedule
        if self.metadata:
            record["metadata"] = dict(self.metadata)
        return record


@dataclass(frozen=True)
class ParallelismSpec:
    """Bindings for the product-space axes of a FluidFT mesh."""

    natural_order: tuple[str, ...]
    bindings: tuple[AxisBinding, ...] = ()

    def bind(self, binding: AxisBinding) -> "ParallelismSpec":
        existing = {b.axis for b in self.bindings}
        if binding.axis in existing:
            raise ValueError(f"axis {binding.axis!r} already has a binding")
        if binding.axis not in self.natural_order:
            raise ValueError(
                f"axis {binding.axis!r} is not in natural order {self.natural_order}"
            )
        return ParallelismSpec(
            natural_order=self.natural_order,
            bindings=self.bindings + (binding,),
        )

    def binding_for(self, axis: str) -> AxisBinding | None:
        for binding in self.bindings:
            if binding.axis == axis:
                return binding
        return None

    def require(self, axis: str, role: AxisRole) -> AxisBinding:
        binding = self.binding_for(axis)
        if binding is None:
            raise ValueError(f"axis {axis!r} is not bound to a runtime")
        if binding.role != role:
            raise ValueError(
                f"axis {axis!r} has role {binding.role!r}, expected {role!r}"
            )
        return binding

    def validate_against_mesh(self, mesh) -> list[str]:
        errors: list[str] = []
        mesh_axes = tuple(mesh.axis_names)
        if self.natural_order != mesh_axes:
            errors.append(
                f"natural_order {self.natural_order!r} must match mesh axes {mesh_axes!r}"
            )
        seen: set[str] = set()
        for binding in self.bindings:
            if binding.axis in seen:
                errors.append(f"duplicate binding for axis {binding.axis!r}")
            seen.add(binding.axis)
            if binding.axis not in mesh_axes:
                errors.append(f"binding axis {binding.axis!r} is not in mesh")
        return errors

    def as_record(self) -> dict[str, Any]:
        return {
            "natural_order": list(self.natural_order),
            "bindings": [binding.as_record() for binding in self.bindings],
        }


def parallelism(*natural_order: str) -> ParallelismSpec:
    return ParallelismSpec(natural_order=tuple(natural_order))


def data_parallel(
    axis: str = "dp",
    *,
    implementation: str = "torch_ddp",
) -> AxisBinding:
    return AxisBinding(
        axis=axis,
        role="data",
        implementation=implementation,
        applies_to=("gradients",),
        state_policy="replicated",
    )


def tensor_parallel(
    axis: str = "tp",
    *,
    implementation: str = "dtensor",
    plan: str = "module_plan",
) -> AxisBinding:
    return AxisBinding(
        axis=axis,
        role="tensor",
        implementation=implementation,
        applies_to=("parameters", "optimizer", "activations"),
        state_policy="reshard",
        metadata={"plan": plan},
    )


def pipeline_parallel(
    axis: str = "pp",
    *,
    implementation: str = "torch_pipeline",
    schedule: str = "1f1b",
    state_source: str = "dp_peer",
) -> AxisBinding:
    return AxisBinding(
        axis=axis,
        role="pipeline",
        implementation=implementation,
        applies_to=("layers", "optimizer", "schedule"),
        state_policy="restore_or_repartition",
        schedule=schedule,
        metadata={"state_source": state_source},
    )


def context_parallel(
    axis: str = "cp",
    *,
    implementation: str = "ring_attention",
    sequence_dim: int = 1,
) -> AxisBinding:
    return AxisBinding(
        axis=axis,
        role="context",
        implementation=implementation,
        applies_to=("sequence_buffers", "kv_cache", "attention_schedule"),
        state_policy="repartition_buffers",
        metadata={"sequence_dim": sequence_dim},
    )


def custom_parallel(
    axis: str,
    *,
    role: AxisRole = "custom",
    implementation: str,
    applies_to: Sequence[str] = (),
    state_policy: str = "custom",
    **metadata: Any,
) -> AxisBinding:
    return AxisBinding(
        axis=axis,
        role=role,
        implementation=implementation,
        applies_to=tuple(applies_to),
        state_policy=state_policy,
        metadata=metadata,
    )


__all__ = [
    "AxisBinding",
    "AxisRole",
    "ParallelismSpec",
    "context_parallel",
    "custom_parallel",
    "data_parallel",
    "parallelism",
    "pipeline_parallel",
    "tensor_parallel",
]
