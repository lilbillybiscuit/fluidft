"""Safety certificates for compiled recovery plans."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class CertificateCheck:
    name: str
    ok: bool
    detail: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RecoveryCertificate:
    checks: tuple[CertificateCheck, ...] = ()

    @property
    def ok(self) -> bool:
        return all(check.ok for check in self.checks)

    @property
    def failures(self) -> tuple[CertificateCheck, ...]:
        return tuple(check for check in self.checks if not check.ok)

    def add(
        self,
        name: str,
        ok: bool,
        detail: str = "",
        **metadata: Any,
    ) -> "RecoveryCertificate":
        return RecoveryCertificate(
            checks=self.checks
            + (CertificateCheck(name=name, ok=bool(ok), detail=detail, metadata=metadata),)
        )

    def require(self) -> None:
        if not self.ok:
            reasons = "; ".join(
                f"{check.name}: {check.detail}" if check.detail else check.name
                for check in self.failures
            )
            raise RuntimeError(f"uncertified Fluid recovery plan: {reasons}")

    def as_record(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checks": [
                {
                    "name": check.name,
                    "ok": check.ok,
                    "detail": check.detail,
                    "metadata": dict(check.metadata),
                }
                for check in self.checks
            ],
        }


__all__ = ["CertificateCheck", "RecoveryCertificate"]
