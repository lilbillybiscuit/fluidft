"""Durable control-log adapters for FluidFT."""

from __future__ import annotations

import json
import threading
from importlib import import_module
from dataclasses import dataclass, field
from typing import Any, Iterable


DURABLE_KINDS = {
    "rank_joined",
    "rank_left",
    "resource_event_recorded",
    "recovery_requested",
    "plan_submitted",
    "plan_prepared",
    "plan_staged",
    "plan_committing",
    "plan_committed",
    "plan_aborted",
    "plan_failed",
    "plan_rejected",
    "membership_epoch_changed",
    "layout_epoch_changed",
    "policy_changed",
    "capabilities_changed",
    "checkpoint_committed",
    "trainer_exited",
}


class ControlLog:
    def append(self, run_id: str, record: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def read_after(self, run_id: str, seq: int) -> list[dict[str, Any]]:
        raise NotImplementedError

    def get_epochs(self, run_id: str) -> tuple[int, int]:
        raise NotImplementedError

    def compare_and_advance_epochs(
        self,
        run_id: str,
        *,
        expected_membership_epoch: int,
        expected_layout_epoch: int,
        next_membership_epoch: int,
        next_layout_epoch: int,
    ) -> bool:
        raise NotImplementedError

    def watch_from(self, run_id: str, seq: int) -> Iterable[dict[str, Any]]:
        yield from self.read_after(run_id, seq)


@dataclass
class MemoryControlLog(ControlLog):
    """In-memory fallback used by tests and no-etcd local demos."""

    records: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    epochs: dict[str, tuple[int, int]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def append(self, run_id: str, record: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            bucket = self.records.setdefault(run_id, [])
            stored = {**record, "durable_seq": len(bucket) + 1}
            bucket.append(stored)
            return stored

    def read_after(self, run_id: str, seq: int) -> list[dict[str, Any]]:
        with self._lock:
            return [
                record
                for record in self.records.get(run_id, [])
                if int(record.get("durable_seq", 0)) > int(seq)
            ]

    def get_epochs(self, run_id: str) -> tuple[int, int]:
        with self._lock:
            return self.epochs.setdefault(run_id, (0, 0))

    def compare_and_advance_epochs(
        self,
        run_id: str,
        *,
        expected_membership_epoch: int,
        expected_layout_epoch: int,
        next_membership_epoch: int,
        next_layout_epoch: int,
    ) -> bool:
        with self._lock:
            current = self.epochs.setdefault(run_id, (0, 0))
            expected = (int(expected_membership_epoch), int(expected_layout_epoch))
            if current != expected:
                return False
            self.epochs[run_id] = (int(next_membership_epoch), int(next_layout_epoch))
            return True


class EtcdControlLog(ControlLog):
    """Small etcd-backed append log.

    The etcd client is loaded dynamically so local tests do not require it
    unless the adapter is constructed.
    """

    def __init__(self, endpoint: str, *, prefix: str = "fluidft") -> None:
        etcd3 = import_module("etcd3")
        endpoint = endpoint.split(",")[0].removeprefix("http://").removeprefix("https://")
        host, _, port_s = endpoint.partition(":")
        self.client = etcd3.client(host=host or "127.0.0.1", port=int(port_s or 2379))
        self.prefix = prefix.strip("/")

    def append(self, run_id: str, record: dict[str, Any]) -> dict[str, Any]:
        next_key = f"/{self.prefix}/runs/{run_id}/next_seq"
        while True:
            value, _meta = self.client.get(next_key)
            durable_seq = int(value.decode("utf-8")) if value else 1
            stored = {**record, "durable_seq": durable_seq}
            log_key = f"/{self.prefix}/runs/{run_id}/log/{durable_seq:020d}"
            compare = (
                self.client.transactions.version(next_key) == 0
                if value is None
                else self.client.transactions.value(next_key) == value
            )
            ok, _responses = self.client.transaction(
                compare=[compare],
                success=[
                    self.client.transactions.put(
                        log_key,
                        json.dumps(stored, sort_keys=True).encode("utf-8"),
                    ),
                    self.client.transactions.put(next_key, str(durable_seq + 1).encode("utf-8")),
                ],
                failure=[],
            )
            if ok:
                return stored

    def read_after(self, run_id: str, seq: int) -> list[dict[str, Any]]:
        prefix = f"/{self.prefix}/runs/{run_id}/log/"
        records: list[dict[str, Any]] = []
        for value, _meta in self.client.get_prefix(prefix):
            record = json.loads(value.decode("utf-8"))
            if int(record.get("durable_seq", 0)) > int(seq):
                records.append(record)
        records.sort(key=lambda item: int(item.get("durable_seq", 0)))
        return records

    def get_epochs(self, run_id: str) -> tuple[int, int]:
        membership, _ = self.client.get(self._epoch_key(run_id, "membership_epoch"))
        layout, _ = self.client.get(self._epoch_key(run_id, "layout_epoch"))
        return (
            int(membership.decode("utf-8")) if membership else 0,
            int(layout.decode("utf-8")) if layout else 0,
        )

    def compare_and_advance_epochs(
        self,
        run_id: str,
        *,
        expected_membership_epoch: int,
        expected_layout_epoch: int,
        next_membership_epoch: int,
        next_layout_epoch: int,
    ) -> bool:
        membership_key = self._epoch_key(run_id, "membership_epoch")
        layout_key = self._epoch_key(run_id, "layout_epoch")
        current_membership, _ = self.client.get(membership_key)
        current_layout, _ = self.client.get(layout_key)
        expected_membership_value = str(int(expected_membership_epoch)).encode("utf-8")
        expected_layout_value = str(int(expected_layout_epoch)).encode("utf-8")
        membership_compare = (
            self.client.transactions.version(membership_key) == 0
            if current_membership is None and int(expected_membership_epoch) == 0
            else self.client.transactions.value(membership_key) == expected_membership_value
        )
        layout_compare = (
            self.client.transactions.version(layout_key) == 0
            if current_layout is None and int(expected_layout_epoch) == 0
            else self.client.transactions.value(layout_key) == expected_layout_value
        )
        ok, _responses = self.client.transaction(
            compare=[membership_compare, layout_compare],
            success=[
                self.client.transactions.put(
                    membership_key,
                    str(int(next_membership_epoch)).encode("utf-8"),
                ),
                self.client.transactions.put(
                    layout_key,
                    str(int(next_layout_epoch)).encode("utf-8"),
                ),
            ],
            failure=[],
        )
        return bool(ok)

    def _epoch_key(self, run_id: str, name: str) -> str:
        return f"/{self.prefix}/runs/{run_id}/{name}"


def is_durable_record(record: dict[str, Any]) -> bool:
    return str(record.get("kind", "")) in DURABLE_KINDS


__all__ = [
    "ControlLog",
    "DURABLE_KINDS",
    "EtcdControlLog",
    "MemoryControlLog",
    "is_durable_record",
]
