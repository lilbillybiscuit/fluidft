"""Shadow buffer / staging area for transactional recovery (design §13).

A ``StagingArea`` captures the prior value of every mutation under an
``op_id`` key, so that on abort the live store can be rolled back to its
pre-op state. This replaces the prior ad-hoc pattern of writing directly
to ``session._objects[...]`` keys (e.g. ``leased_devices``,
``per_replica_tp_groups``), which had no symmetric rollback path.

Two-step lifecycle per op:

    staging.mutate(op_id, store, key, new_value)   # captures prior, applies new
    staging.commit(op_id)                          # success: discard captures
    staging.abort(op_id, store=store)              # failure: restore prior

For purely informational staging (no live mutation), use the older
``stage()`` API; ``commit/abort`` still release/discard the entries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, MutableMapping


_ABSENT = object()
"""Sentinel marking 'key did not exist before this op'. On abort we
``pop()`` the key rather than restoring a None placeholder."""


@dataclass
class StagedEntry:
    op_id: str
    key: str
    value: Any
    prior: Any = _ABSENT
    inverse: Any = None  # legacy: optional caller-supplied inverse hook


@dataclass
class StagingArea:
    _entries: list[StagedEntry] = field(default_factory=list)
    _committed: list[StagedEntry] = field(default_factory=list)

    def stage(self, op_id: str, key: str, value: Any, *, inverse: Any = None) -> None:
        """Record an entry without mutating any store. Used for informational
        staging (e.g. tracking handler intent for tests)."""
        self._entries.append(StagedEntry(op_id=op_id, key=key, value=value, inverse=inverse))

    def mutate(
        self,
        op_id: str,
        store: MutableMapping[str, Any] | None,
        key: str,
        new_value: Any,
    ) -> Any:
        """Capture ``store[key]`` (or _ABSENT), then assign ``new_value``.

        On ``abort(op_id, store=store)`` the prior value is written back, or
        the key is popped if it was absent. Returns the captured prior value
        (or _ABSENT). If ``store`` is None, only the entry is recorded; this
        keeps unit tests that exercise the pure data structure simple.
        """
        prior = _ABSENT
        if store is not None:
            prior = store.get(key, _ABSENT)
            store[key] = new_value
        self._entries.append(
            StagedEntry(op_id=op_id, key=key, value=new_value, prior=prior)
        )
        return prior

    def get_staged(self, op_id: str, key: str, default: Any = None) -> Any:
        for entry in reversed(self._entries):
            if entry.op_id == op_id and entry.key == key:
                return entry.value
        return default

    def staged_for(self, op_id: str) -> list[StagedEntry]:
        return [e for e in self._entries if e.op_id == op_id]

    def commit(self, op_id: str) -> list[StagedEntry]:
        """Release entries for ``op_id`` to the committed pool, return them.

        On commit, the live store already holds the new values; we just drop
        the captured priors (no longer needed for rollback)."""
        released = self.staged_for(op_id)
        self._entries = [e for e in self._entries if e.op_id != op_id]
        self._committed.extend(released)
        return released

    def abort(
        self,
        op_id: str,
        *,
        store: MutableMapping[str, Any] | None = None,
    ) -> list[StagedEntry]:
        """Discard staged entries for ``op_id``. If ``store`` is provided,
        restore each entry's prior value (or pop if it was absent), processed
        in reverse stage order so chained mutations on the same key unwind
        correctly."""
        discarded = self.staged_for(op_id)
        if store is not None:
            for entry in reversed(discarded):
                if entry.prior is _ABSENT:
                    store.pop(entry.key, None)
                else:
                    store[entry.key] = entry.prior
        self._entries = [e for e in self._entries if e.op_id != op_id]
        return discarded

    def abort_all(
        self,
        *,
        store: MutableMapping[str, Any] | None = None,
    ) -> list[StagedEntry]:
        """Discard every staged entry, restoring priors when ``store`` is
        provided. Used for plan-level abort before any per-op compensation."""
        discarded = list(self._entries)
        if store is not None:
            for entry in reversed(discarded):
                if entry.prior is _ABSENT:
                    store.pop(entry.key, None)
                else:
                    store[entry.key] = entry.prior
        self._entries = []
        return discarded

    def has_staged(self, op_id: str) -> bool:
        return any(e.op_id == op_id for e in self._entries)

    def __len__(self) -> int:  # pragma: no cover - convenience
        return len(self._entries)


__all__ = ["StagingArea", "StagedEntry"]
