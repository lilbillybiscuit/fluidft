"""User-facing Fluid-RLC session API."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from fluidft.api.boundary import Boundary, BoundarySnapshot
from fluidft.api.policy import RecoveryPolicy
from fluidft.core.state import LayoutState, MeshSpec, RealizationSpec, ResourceEvent, simple_dp_state
from fluidft.planner.solver import RecoveryDecision, RecoverySolver


@dataclass
class FluidSession:
    policy: RecoveryPolicy = field(default_factory=RecoveryPolicy)
    backend: str | Any = "pytorch"
    job_name: str = "fluid-job"
    state: LayoutState | None = None
    solver: RecoverySolver | None = None
    epoch: int = 0
    global_step: int = 0

    def __post_init__(self) -> None:
        if self.solver is None:
            self.solver = RecoverySolver(policy=self.policy)
        self._objects: dict[str, Any] = {}
        self._boundaries: list[BoundarySnapshot] = []
        self._checkpoint_manager = None

    def __enter__(self) -> "FluidSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def register_mesh(self, mesh: Any) -> Any:
        self._objects["mesh"] = mesh
        if self.state is not None and isinstance(mesh, MeshSpec):
            from dataclasses import replace
            from fluidft.core.state import Organization

            self.state = replace(self.state, organization=Organization(meshes={mesh.name: mesh}))
        return mesh

    def realize(self, realization: Any) -> Any:
        self._objects.setdefault("realizations", []).append(realization)
        if self.state is not None:
            from dataclasses import replace

            self.state = replace(
                self.state,
                realizations=(*self.state.realizations, _realization_spec(realization)),
            )
        return realization

    def prepare(self, *objects: Any, **named: Any):
        if named:
            self._objects.update(named)
            if "dataloader" in named:
                self._objects["loader"] = named["dataloader"]
            if len(named) == 1:
                return next(iter(named.values()))
            return tuple(named.values())
        if len(objects) == 1:
            return objects[0]
        return objects

    def prepare_ddp(
        self,
        *,
        model: Any,
        optimizer: Any,
        dataset: Any | None = None,
        dataloader: Any | None = None,
        scheduler: Any | None = None,
        batch_size: int | None = None,
    ):
        from fluidft.backend.pytorch.adapter import PyTorchBackendAdapter

        adapter = PyTorchBackendAdapter(policy=self.policy, session=self)
        prepared = adapter.prepare_ddp(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            dataset=dataset,
            dataloader=dataloader,
            batch_size=batch_size,
        )
        self._objects.update(
            {
                "model": prepared.model,
                "optimizer": prepared.optimizer,
                "scheduler": prepared.scheduler,
                "loader": prepared.loader,
                "sampler": prepared.sampler,
                "ddp_state": prepared.ddp_state,
            }
        )
        return prepared.as_tuple()

    def loader(self, dataloader: Iterable[Any]) -> Iterable[Any]:
        return dataloader

    def boundary(self, name: str = "train_step", **metadata: Any) -> Boundary:
        return Boundary(self, name=name, **metadata)

    def _boundary_enter(self, snapshot: BoundarySnapshot) -> None:
        self._boundaries.append(snapshot)
        if self.state is not None:
            from dataclasses import replace
            from fluidft.core.state import BoundaryStack

            self.state = replace(
                self.state,
                boundaries=BoundaryStack(tuple(self._boundaries)),
            )

    def _boundary_exit(self, _name: str, committed: bool) -> None:
        if committed:
            self.global_step += 1

    def should_checkpoint(self, every_steps: int | None = None) -> bool:
        if every_steps is None:
            every_steps = int(self.policy.metadata.get("checkpoint_interval_steps", 0) or 0)
        return every_steps > 0 and self.global_step > 0 and self.global_step % every_steps == 0

    def maybe_async_checkpoint(self, every_steps: int = 500):
        if self.should_checkpoint(every_steps):
            return self.checkpoint_async()
        return None

    def checkpoint_async(self, path: str | Path | None = None):
        from fluidft.backend.pytorch.dcp import DCPCheckpointManager

        if self._checkpoint_manager is None:
            directory = path or self.policy.metadata.get("checkpoint_dir", "./ckpts")
            self._checkpoint_manager = DCPCheckpointManager(directory)
        return self._checkpoint_manager.async_save(
            step=self.global_step,
            model=self._objects.get("model"),
            optimizer=self._objects.get("optimizer"),
            scheduler=self._objects.get("scheduler"),
            fluid_state={"epoch": self.epoch, "global_step": self.global_step},
        )

    def recover(
        self,
        events: ResourceEvent | list[ResourceEvent] | tuple[ResourceEvent, ...],
        *,
        execute: bool = False,
    ) -> RecoveryDecision:
        if self.state is None:
            world_size = int(self._objects.get("world_size", 1))
            self.state = simple_dp_state(world_size, policy=self.policy)
        if isinstance(events, ResourceEvent):
            event_batch = (events,)
        else:
            event_batch = tuple(events)
        assert self.solver is not None
        decision = self.solver.plan(self.state, event_batch)
        if decision.ok:
            self.state = decision.plan.target_state
            self.epoch = self.state.epoch
        if execute and decision.ok:
            decision.plan.certificate.require()
        return decision


def session(
    *,
    policy: RecoveryPolicy | None = None,
    backend: str | Any = "pytorch",
    job_name: str = "fluid-job",
    state: LayoutState | None = None,
) -> FluidSession:
    return FluidSession(
        policy=policy or RecoveryPolicy(),
        backend=backend,
        job_name=job_name,
        state=state,
    )


def _realization_spec(realization: Any) -> RealizationSpec:
    return RealizationSpec(
        name=str(getattr(realization, "name", getattr(realization, "kind", "custom"))),
        kind=str(getattr(realization, "kind", getattr(realization, "name", "custom"))),
        axes=tuple(getattr(realization, "axes", ())),
        params=dict(getattr(realization, "params", {}) or {}),
        backend=str(getattr(realization, "backend", "pytorch")),
    )


__all__ = ["FluidSession", "session"]
