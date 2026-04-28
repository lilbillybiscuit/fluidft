"""Declarative recovery syntax for FluidFT transition programs.

This module is deliberately small and framework-neutral.  It does not execute
transitions.  It gives benchmarks, sidecars, and future runtime adapters a
shared way to describe recovery intent before that intent is lowered into the
existing transition grammar and backend-specific execution steps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence


JsonMap = dict[str, Any]


def _jsonable(value: Any) -> Any:
    if isinstance(value, RecoveryRule):
        return value.as_record()
    if isinstance(value, TransitionExpr):
        return value.as_record()
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value


@dataclass(frozen=True)
class TransitionExpr:
    """One declarative transition expression.

    ``name`` should correspond to a FluidFT transition or a recovery-planning
    directive.  ``then`` steps run in the same membership epoch.  ``later``
    steps are parked until a future event, usually a spare becoming available.
    """

    name: str
    args: JsonMap = field(default_factory=dict)
    guards: tuple[str, ...] = ()
    then_steps: tuple["TransitionExpr", ...] = ()
    later_steps: tuple["TransitionExpr", ...] = ()

    def when(self, *guards: str) -> "TransitionExpr":
        """Require one or more symbolic predicates before this expression applies."""
        return TransitionExpr(
            name=self.name,
            args=dict(self.args),
            guards=self.guards + tuple(guards),
            then_steps=self.then_steps,
            later_steps=self.later_steps,
        )

    def then(self, *steps: "TransitionExpr") -> "TransitionExpr":
        """Append same-epoch follow-up steps."""
        return TransitionExpr(
            name=self.name,
            args=dict(self.args),
            guards=self.guards,
            then_steps=self.then_steps + tuple(steps),
            later_steps=self.later_steps,
        )

    def later(self, *steps: "TransitionExpr") -> "TransitionExpr":
        """Append future-epoch follow-up steps."""
        return TransitionExpr(
            name=self.name,
            args=dict(self.args),
            guards=self.guards,
            then_steps=self.then_steps,
            later_steps=self.later_steps + tuple(steps),
        )

    def as_record(self) -> JsonMap:
        record: JsonMap = {"op": self.name}
        if self.args:
            record["args"] = _jsonable(self.args)
        if self.guards:
            record["when"] = list(self.guards)
        if self.then_steps:
            record["then"] = [step.as_record() for step in self.then_steps]
        if self.later_steps:
            record["later"] = [step.as_record() for step in self.later_steps]
        return record

    def pretty(self, indent: int = 0) -> str:
        pad = " " * indent
        args = ", ".join(f"{k}={v}" for k, v in self.args.items())
        head = f"{pad}{self.name}({args})" if args else f"{pad}{self.name}()"
        if self.guards:
            head += " when " + " and ".join(self.guards)
        lines = [head]
        for step in self.then_steps:
            lines.append(f"{pad}  then {step.pretty(indent + 7).lstrip()}")
        for step in self.later_steps:
            lines.append(f"{pad}  later {step.pretty(indent + 8).lstrip()}")
        return "\n".join(lines)


@dataclass(frozen=True)
class RecoveryRule:
    """A recovery rule that chooses among ordered transition expressions."""

    event: str
    boundary: str = "step"
    choices: tuple[TransitionExpr, ...] = ()
    name: str | None = None
    metadata: JsonMap = field(default_factory=dict)

    def choose(self, *choices: TransitionExpr) -> "RecoveryRule":
        """Return a rule with ordered fallback choices."""
        return RecoveryRule(
            event=self.event,
            boundary=self.boundary,
            choices=self.choices + tuple(choices),
            name=self.name,
            metadata=dict(self.metadata),
        )

    def at(self, boundary: str) -> "RecoveryRule":
        """Set the boundary where this rule is allowed to commit."""
        return RecoveryRule(
            event=self.event,
            boundary=boundary,
            choices=self.choices,
            name=self.name,
            metadata=dict(self.metadata),
        )

    def named(self, name: str) -> "RecoveryRule":
        return RecoveryRule(
            event=self.event,
            boundary=self.boundary,
            choices=self.choices,
            name=name,
            metadata=dict(self.metadata),
        )

    def with_metadata(self, **metadata: Any) -> "RecoveryRule":
        merged = dict(self.metadata)
        merged.update(metadata)
        return RecoveryRule(
            event=self.event,
            boundary=self.boundary,
            choices=self.choices,
            name=self.name,
            metadata=merged,
        )

    @property
    def primary(self) -> TransitionExpr | None:
        return self.choices[0] if self.choices else None

    def as_record(self) -> JsonMap:
        record: JsonMap = {
            "event": self.event,
            "boundary": self.boundary,
            "choices": [choice.as_record() for choice in self.choices],
        }
        if self.name is not None:
            record["name"] = self.name
        if self.metadata:
            record["metadata"] = _jsonable(self.metadata)
        return record

    def as_recovery_plan(self) -> JsonMap:
        """Record shape intended for ``RecoveryProposal.plan``."""
        return {"syntax": self.as_record()}

    def pretty(self) -> str:
        title = f"on {self.event} at {self.boundary}"
        if self.name:
            title += f" as {self.name}"
        lines = [title]
        for idx, choice in enumerate(self.choices, start=1):
            rendered = choice.pretty(indent=4)
            lines.append(f"  choice {idx}:")
            lines.append(rendered)
        return "\n".join(lines)


def on(event: str) -> RecoveryRule:
    """Start a recovery rule for an event name."""
    return RecoveryRule(event=event)


def expr(name: str, **args: Any) -> TransitionExpr:
    return TransitionExpr(name=name, args=dict(args))


def drop_unit(
    axis: str,
    position: str | int = "$fault.position",
    *,
    scope: str = "local",
) -> TransitionExpr:
    return expr("drop_unit", axis=axis, position=position, scope=scope)


def drop_node(
    node: str | int = "$fault.node",
    *,
    axis: str = "dp",
    scope: str = "local",
) -> TransitionExpr:
    return expr("drop_node", node=node, axis=axis, scope=scope)


def park_spares(
    devices: str | Sequence[int] = "$eligible_spares",
    *,
    pool: str = "warm",
    state: str = "spare",
) -> TransitionExpr:
    """Mark devices as inactive spare capacity for a later recovery epoch."""
    return expr("park_spares", devices=devices, pool=pool, state=state)


def swap(
    failed: str | int = "$fault.device",
    spare: str | int = "$pool:warm",
    *,
    pool: str = "warm",
) -> TransitionExpr:
    return expr("swap", failed=failed, spare=spare, pool=pool)


def grow(
    axis: str,
    *,
    count: int = 1,
    pool: str = "warm",
    scope: str = "cohort",
) -> TransitionExpr:
    return expr("grow", axis=axis, count=count, pool=pool, scope=scope)


def repartition_stage(
    axis: str = "pp",
    failed_position: str | int = "$fault.position",
    *,
    state_source: str = "dp_peer",
) -> TransitionExpr:
    return expr(
        "repartition_stage",
        axis=axis,
        failed_position=failed_position,
        state_source=state_source,
    )


def restore_stage(
    *,
    source: str = "dp_peer",
    axis: str = "pp",
    stage: str | int = "$fault.position",
) -> TransitionExpr:
    return expr("restore_stage", source=source, axis=axis, stage=stage)


def drain_pipeline(*, boundary: str = "optimizer_step") -> TransitionExpr:
    return expr("drain_pipeline", boundary=boundary)


def rebuild_schedule(*, axis: str = "pp") -> TransitionExpr:
    return expr("rebuild_schedule", axis=axis)


def admit_spares(
    *,
    pool: str = "warm",
    mode: str = "swap",
    axis: str | None = None,
) -> TransitionExpr:
    args: JsonMap = {"pool": pool, "mode": mode}
    if axis is not None:
        args["axis"] = axis
    return expr("admit_spares", **args)


def rebuild_groups(*, axes: Iterable[str] = ("dp", "tp", "pp")) -> TransitionExpr:
    return expr("rebuild_groups", axes=list(axes))


def checkpoint_fallback() -> TransitionExpr:
    return expr("checkpoint_fallback")


__all__ = [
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
]
