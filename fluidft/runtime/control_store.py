"""Helpers for selecting and launching FluidFT-managed control stores."""

from __future__ import annotations

import hashlib
import os
import shutil
import socket
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EtcdMember:
    rank: int
    host: str
    client_port: int
    peer_port: int

    @property
    def name(self) -> str:
        return f"rank-{self.rank}"

    @property
    def client_url(self) -> str:
        return f"http://{self.host}:{self.client_port}"

    @property
    def peer_url(self) -> str:
        return f"http://{self.host}:{self.peer_port}"


def find_etcd_binary(path_override: str | None = None) -> str | None:
    if path_override:
        return path_override if Path(path_override).exists() else None
    return shutil.which("etcd")


def rank_hosts(world_size: int, hostfile: str | None = None) -> dict[int, str]:
    if not hostfile:
        return {}
    path = Path(hostfile)
    if not path.exists():
        return {}
    hosts = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not hosts:
        return {}
    if len(hosts) >= world_size:
        return {rank: hosts[rank] for rank in range(world_size)}
    return {rank: hosts[rank % len(hosts)] for rank in range(world_size)}


def select_etcd_member_ranks(
    *,
    run_id: str,
    world_size: int,
    replicas: int,
    rank_to_host: dict[int, str] | None = None,
) -> list[int]:
    replica_count = max(1, min(int(replicas), int(world_size)))
    candidates = list(range(int(world_size)))
    rank_to_host = rank_to_host or {}

    preferred: list[int] = []
    seen_hosts: set[str] = set()
    for rank in _stable_shuffle(candidates, seed=f"{run_id}:{world_size}:hosts"):
        host = rank_to_host.get(rank)
        if host is None or host in seen_hosts:
            continue
        preferred.append(rank)
        seen_hosts.add(host)
        if len(preferred) == replica_count:
            return sorted(preferred)

    for rank in _stable_shuffle(candidates, seed=f"{run_id}:{world_size}:ranks"):
        if rank not in preferred:
            preferred.append(rank)
        if len(preferred) == replica_count:
            break
    return sorted(preferred)


def build_etcd_members(
    *,
    selected_ranks: list[int],
    rank_to_host: dict[int, str] | None = None,
    client_port: int = 2379,
    peer_port: int = 2380,
) -> list[EtcdMember]:
    current_host = socket.gethostname()
    rank_to_host = rank_to_host or {}
    members: list[EtcdMember] = []
    used_ports: dict[str, set[int]] = {}
    for offset, rank in enumerate(sorted(selected_ranks)):
        host = rank_to_host.get(rank, current_host)
        ports = used_ports.setdefault(host, set())
        c_port = int(client_port) + offset
        p_port = int(peer_port) + offset
        while c_port in ports or p_port in ports:
            c_port += 1
            p_port += 1
        ports.update({c_port, p_port})
        members.append(EtcdMember(rank=rank, host=host, client_port=c_port, peer_port=p_port))
    return members


def initial_cluster(members: list[EtcdMember]) -> str:
    return ",".join(f"{member.name}={member.peer_url}" for member in members)


def start_etcd_member(
    *,
    etcd_bin: str,
    member: EtcdMember,
    members: list[EtcdMember],
    run_id: str,
    data_dir: str | Path,
    stdout,
    stderr,
) -> subprocess.Popen:
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    command = [
        etcd_bin,
        "--name",
        member.name,
        "--listen-client-urls",
        f"http://0.0.0.0:{member.client_port}",
        "--advertise-client-urls",
        member.client_url,
        "--listen-peer-urls",
        f"http://0.0.0.0:{member.peer_port}",
        "--initial-advertise-peer-urls",
        member.peer_url,
        "--initial-cluster",
        initial_cluster(members),
        "--initial-cluster-token",
        f"fluidft-{run_id}",
        "--initial-cluster-state",
        "new",
        "--data-dir",
        str(data_dir),
    ]
    return subprocess.Popen(command, stdout=stdout, stderr=stderr, start_new_session=True)


def _stable_shuffle(values: list[int], *, seed: str) -> list[int]:
    return sorted(
        values,
        key=lambda value: hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest(),
    )


def control_store_mode(world_size: int, explicit: str | None = None) -> str:
    mode = (explicit or os.environ.get("FLUIDFT_CONTROL_STORE") or "auto-etcd").lower()
    if mode in {"memory", "auto-etcd", "external-etcd"}:
        return mode
    raise ValueError(f"unsupported FluidFT control store: {mode}")


__all__ = [
    "EtcdMember",
    "build_etcd_members",
    "control_store_mode",
    "find_etcd_binary",
    "initial_cluster",
    "rank_hosts",
    "select_etcd_member_ranks",
    "start_etcd_member",
]
