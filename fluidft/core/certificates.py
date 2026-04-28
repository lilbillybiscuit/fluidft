"""Machine-readable recovery-plan certificates."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CertificateItem:
    name: str
    ok: bool
    reason: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ok": self.ok,
            "reason": self.reason,
            "evidence": dict(self.evidence),
        }


@dataclass(frozen=True)
class Certificate:
    items: tuple[CertificateItem, ...] = ()

    @property
    def ok(self) -> bool:
        return all(item.ok for item in self.items)

    @property
    def failures(self) -> tuple[CertificateItem, ...]:
        return tuple(item for item in self.items if not item.ok)

    def add(
        self,
        name: str,
        ok: bool,
        reason: str = "",
        **evidence: Any,
    ) -> "Certificate":
        return Certificate(
            self.items
            + (
                CertificateItem(
                    name=name,
                    ok=bool(ok),
                    reason=reason,
                    evidence=evidence,
                ),
            )
        )

    def extend(self, items: list[CertificateItem] | tuple[CertificateItem, ...]) -> "Certificate":
        return Certificate(self.items + tuple(items))

    def require(self) -> None:
        if self.ok:
            return
        details = "; ".join(
            f"{item.name}: {item.reason}" if item.reason else item.name
            for item in self.failures
        )
        raise RuntimeError(f"uncertified Fluid-RLC recovery plan: {details}")

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "items": [item.as_dict() for item in self.items]}


__all__ = ["Certificate", "CertificateItem"]
