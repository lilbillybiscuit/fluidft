"""Transactional executor shell for compiled recovery plans.

This executor is intentionally conservative: it records and invokes backend
hooks only when they are present.  It is a safe integration seam for PyTorch
or JAX runtimes without claiming that stock frameworks can mutate arbitrary
TP/PP process groups live.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from fluidft.recovery.certificate import RecoveryCertificate
from fluidft.recovery.ir import MigrationPlan


@dataclass
class ExecutionRecord:
    plan: MigrationPlan
    committed: bool
    ops: list[str] = field(default_factory=list)


@dataclass
class RecoveryExecutor:
    backend: Any | None = None
    records: list[ExecutionRecord] = field(default_factory=list)

    def execute(
        self,
        plan: MigrationPlan,
        certificate: RecoveryCertificate,
    ) -> ExecutionRecord:
        certificate.require()
        record = ExecutionRecord(plan=plan, committed=False)
        try:
            for op in plan.ops:
                record.ops.append(op.op)
                self._dispatch(op.op, op.args)
            record.committed = True
        finally:
            self.records.append(record)
        return record

    def _dispatch(self, op: str, args) -> None:
        if self.backend is None:
            return
        lower = op.lower()
        if lower.startswith("rollback") and hasattr(self.backend, "rollback_boundary"):
            self.backend.rollback_boundary(args.get("boundary_id", "optimizer_step"))
        elif lower.startswith("abort") and hasattr(self.backend, "abort_active_group"):
            self.backend.abort_active_group()
        elif lower.startswith("rebuild") and hasattr(self.backend, "rebuild_membership"):
            self.backend.rebuild_membership(tuple(args.get("survivor_ranks", ())))
        elif lower.startswith("load") and hasattr(self.backend, "load_checkpoint"):
            self.backend.load_checkpoint(args.get("path", ""), args.get("layout"))


__all__ = ["ExecutionRecord", "RecoveryExecutor"]
