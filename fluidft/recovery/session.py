"""Small user-facing session facade for declarative training loops."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

from fluidft.recovery.executor import RecoveryExecutor
from fluidft.recovery.policy import RecoveryPolicy
from fluidft.recovery.solver import RecoveryDecision, RecoverySolver
from fluidft.recovery.state import FaultBatch, FaultEvent, RuntimeState


@dataclass
class FluidSession:
    policy: RecoveryPolicy = field(default_factory=RecoveryPolicy)
    state: RuntimeState | None = None
    backend: Any | None = None
    solver: RecoverySolver | None = None
    executor: RecoveryExecutor | None = None

    def __post_init__(self) -> None:
        if self.solver is None:
            self.solver = RecoverySolver(
                policy=self.policy,
                capabilities=getattr(self.backend, "capabilities", None),
            )
        if self.executor is None:
            self.executor = RecoveryExecutor(backend=self.backend)

    def __enter__(self) -> "FluidSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def prepare(self, *objects):
        """Return training objects unchanged while registering the session.

        Framework-specific wrappers can specialize this later.  Keeping the
        default as identity makes existing PyTorch code adopt Fluid with very
        small syntactic changes.
        """

        if len(objects) == 1:
            return objects[0]
        return objects

    def loader(self, dataloader):
        return iter(dataloader)

    @contextmanager
    def boundary(self, name: str = "train_step") -> Iterator[None]:
        yield None

    def backward(self, loss) -> None:
        loss.backward()

    def step(self, optimizer, *, zero_grad: bool = True) -> None:
        optimizer.step()
        if zero_grad:
            optimizer.zero_grad(set_to_none=True)

    def recover(
        self,
        faults: FaultBatch | FaultEvent | list[FaultEvent] | tuple[FaultEvent, ...],
        *,
        execute: bool = False,
    ) -> RecoveryDecision:
        if self.state is None:
            raise ValueError("FluidSession.recover requires a RuntimeState")
        assert self.solver is not None
        decision = self.solver.recover(self.state, faults)
        if decision.ok:
            self.state = self.state.with_training(decision.require().target_state)
            if execute:
                assert self.executor is not None
                self.executor.execute(decision.require(), decision.certificate)
        return decision


def session(
    *,
    policy: RecoveryPolicy | None = None,
    state: RuntimeState | None = None,
    backend: Any | None = None,
    solver: RecoverySolver | None = None,
) -> FluidSession:
    return FluidSession(
        policy=policy or RecoveryPolicy(),
        state=state,
        backend=backend,
        solver=solver,
    )


__all__ = ["FluidSession", "session"]
