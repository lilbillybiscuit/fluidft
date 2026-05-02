#!/usr/bin/env python3
"""Scan scavenge_gpu nodes from `scontrol -o show node`."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any


BAD_STATE_TOKENS = {
    "down",
    "drain",
    "drained",
    "draining",
    "fail",
    "failing",
    "maint",
    "maintenance",
    "planned",
    "reserved",
    "resv",
}
EMPTY_VALUES = {"", "(null)", "null", "none", "n/a"}


def _parse_record(line: str) -> dict[str, str]:
    record: dict[str, str] = {}
    for token in line.strip().split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        record[key] = value
    return record


def _parse_records(text: str) -> list[dict[str, str]]:
    return [_parse_record(line) for line in text.splitlines() if line.strip()]


def _partition_names(record: dict[str, str]) -> set[str]:
    raw = record.get("Partitions") or record.get("Partition") or ""
    return {part.strip().rstrip("*") for part in raw.split(",") if part.strip()}


def _state_tokens(state: str) -> set[str]:
    return {token for token in re.split(r"[^A-Za-z0-9]+", state.lower()) if token}


def _reservation_values(record: dict[str, str]) -> list[str]:
    values = []
    for key in ("ReservationName", "Reservation", "Reservations"):
        value = record.get(key, "")
        if value.lower() not in EMPTY_VALUES:
            values.append(value)
    return values


def _parse_gres(gres: str) -> Counter[str]:
    totals: Counter[str] = Counter()
    if gres.lower() in EMPTY_VALUES:
        return totals
    for item in gres.split(","):
        item = item.strip()
        if not item.startswith("gpu"):
            continue
        match = re.match(r"gpu(?::([^:(),]+))?:(\d+)", item)
        if not match:
            continue
        model = (match.group(1) or "untyped").lower()
        totals[model] += int(match.group(2))
    return totals


def _parse_alloc_tres(alloc_tres: str) -> Counter[str]:
    allocated: Counter[str] = Counter()
    if alloc_tres.lower() in EMPTY_VALUES:
        return allocated
    for item in alloc_tres.split(","):
        item = item.strip()
        match = re.match(r"gres/gpu(?::([^=]+))?=(\d+(?:\.\d+)?)$", item)
        if not match:
            continue
        model = (match.group(1) or "untyped").lower()
        allocated[model] += int(float(match.group(2)))
    return allocated


def _parse_int_field(record: dict[str, str], *names: str) -> int | None:
    for name in names:
        value = record.get(name)
        if value is None or value.lower() in EMPTY_VALUES:
            continue
        try:
            return int(float(value))
        except ValueError:
            continue
    return None


def _idle_cpus(record: dict[str, str]) -> int | None:
    total = _parse_int_field(record, "CPUTot", "TotalCPUs")
    allocated = _parse_int_field(record, "CPUAlloc", "AllocCPUs")
    if total is None or allocated is None:
        return None
    return max(0, total - allocated)


def _free_by_model(total: Counter[str], allocated: Counter[str]) -> tuple[Counter[str], int]:
    free: Counter[str] = Counter()
    typed_alloc = Counter({model: count for model, count in allocated.items() if model != "untyped"})
    generic_alloc = allocated.get("untyped", 0)
    if typed_alloc:
        for model, count in total.items():
            free[model] = max(0, count - typed_alloc.get(model, 0))
        if "untyped" in total:
            free["untyped"] = max(0, total["untyped"] - generic_alloc)
        return free, 0
    if generic_alloc and len(total) == 1:
        model = next(iter(total))
        free[model] = max(0, total[model] - generic_alloc)
        return free, 0
    for model, count in total.items():
        free[model] = count
    return free, generic_alloc


def _reject_reason(record: dict[str, str], partition: str) -> str | None:
    if partition not in _partition_names(record):
        return "partition_mismatch"
    reservations = _reservation_values(record)
    if reservations:
        return "reservation:" + ",".join(reservations)
    bad = sorted(token for token in _state_tokens(record.get("State", "")) if token in BAD_STATE_TOKENS)
    if bad:
        return "bad_state:" + ",".join(bad)
    return None


def build_summary(text: str, partition: str = "scavenge_gpu") -> dict[str, Any]:
    accepted_nodes = []
    eligible_nodes = []
    rejected_nodes = []
    totals_by_model: Counter[str] = Counter()
    allocated_by_model: Counter[str] = Counter()
    free_by_model: Counter[str] = Counter()
    unattributed_allocated = 0
    for record in _parse_records(text):
        name = record.get("NodeName", "unknown")
        total = _parse_gres(record.get("Gres", ""))
        allocated = _parse_alloc_tres(record.get("AllocTRES", ""))
        if not total and partition not in _partition_names(record):
            continue
        free, unattributed = _free_by_model(total, allocated)
        node = {
            "node": name,
            "state": record.get("State", ""),
            "partitions": sorted(_partition_names(record)),
            "gres": record.get("Gres", ""),
            "alloc_tres": record.get("AllocTRES", ""),
            "cpu_total": _parse_int_field(record, "CPUTot", "TotalCPUs"),
            "cpu_allocated": _parse_int_field(record, "CPUAlloc", "AllocCPUs"),
            "idle_cpus": _idle_cpus(record),
            "total_gpus": dict(sorted(total.items())),
            "allocated_gpus": dict(sorted(allocated.items())),
            "free_gpus": dict(sorted((model, count) for model, count in free.items() if count)),
            "unattributed_allocated_gpus": unattributed,
        }
        reason = _reject_reason(record, partition)
        if reason or not total:
            node["reason"] = reason or "no_gpu_gres"
            rejected_nodes.append(node)
            continue
        accepted_nodes.append(node)
        schedulable = sum(free.values()) > 0 and (node["idle_cpus"] is None or node["idle_cpus"] > 0)
        node["schedulable"] = schedulable
        if sum(free.values()) > 0 and not schedulable:
            node["reason"] = "no_idle_cpus"
        if schedulable:
            eligible_nodes.append(node)
        totals_by_model.update(total)
        allocated_by_model.update(allocated)
        if schedulable:
            free_by_model.update(free)
        unattributed_allocated += unattributed
    return {
        "partition": partition,
        "accepted_node_count": len(accepted_nodes),
        "eligible_node_count": len(eligible_nodes),
        "rejected_node_count": len(rejected_nodes),
        "total_gpus_by_model": dict(sorted(totals_by_model.items())),
        "allocated_gpus_by_model": dict(sorted(allocated_by_model.items())),
        "free_gpus_by_model": dict(sorted((model, count) for model, count in free_by_model.items() if count)),
        "unattributed_allocated_gpus": unattributed_allocated,
        "eligible_nodes": eligible_nodes,
        "accepted_nodes": accepted_nodes,
        "rejected_nodes": rejected_nodes,
    }


def _read_scontrol(input_path: str | None) -> str:
    if input_path:
        return Path(input_path).read_text()
    proc = subprocess.run(
        ["scontrol", "-o", "show", "node"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return proc.stdout


def _print_human(payload: dict[str, Any]) -> None:
    print(
        "partition={partition} accepted_nodes={accepted_node_count} "
        "eligible_nodes={eligible_node_count} rejected_nodes={rejected_node_count}".format(**payload)
    )
    print("free_gpus_by_model:")
    if payload["free_gpus_by_model"]:
        for model, count in payload["free_gpus_by_model"].items():
            print(f"  {model}: {count}")
    else:
        print("  none")
    if payload["unattributed_allocated_gpus"]:
        print(f"unattributed_allocated_gpus: {payload['unattributed_allocated_gpus']}")
    print("eligible_nodes:")
    for node in payload["eligible_nodes"]:
        free = ",".join(f"{model}={count}" for model, count in node["free_gpus"].items())
        print(f"  {node['node']} state={node['state']} free={free or 'none'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--partition", default="scavenge_gpu")
    parser.add_argument("--input", default=None, help="captured `scontrol -o show node` output")
    parser.add_argument("--json", action="store_true", help="write JSON instead of text")
    args = parser.parse_args(argv)
    try:
        payload = build_summary(_read_scontrol(args.input), args.partition)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"failed to read scontrol node data: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        _print_human(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
