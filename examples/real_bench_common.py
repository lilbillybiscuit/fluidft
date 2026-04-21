from __future__ import annotations

import json
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

SEED = 1234
LR = 1e-3


@dataclass
class RunCfg:
    strategy: str
    model: str
    scenario: str
    world_size: int = 8
    n_before: int = 12
    n_after: int = 12
    n_warmup: int = 3
    rank_to_drop: int = 3
    second_rank_to_drop: int = 5
    second_kill_offset: int = 8
    batch: int = 32
    ckpt_every: int = 5
    sample_util: bool = True


class TinyMLP(nn.Module):
    name = "tiny"

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
        )

    def forward(self, x):
        return self.net(x)

    @staticmethod
    def make_batch(rank, device, batch=64):
        g = torch.Generator(device=device).manual_seed(SEED + rank)
        gy = torch.Generator(device=device).manual_seed(SEED + 9999)
        x = torch.randn(batch, 512, generator=g, device=device)
        y = torch.randn(batch, 512, generator=gy, device=device)
        return x, y


class MidMLP(nn.Module):
    name = "mid"

    def __init__(self):
        super().__init__()
        layers = []
        for _ in range(6):
            layers += [nn.Linear(2048, 2048), nn.GELU()]
        layers.append(nn.Linear(2048, 2048))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    @staticmethod
    def make_batch(rank, device, batch=64):
        g = torch.Generator(device=device).manual_seed(SEED + rank)
        gy = torch.Generator(device=device).manual_seed(SEED + 9999)
        x = torch.randn(batch, 2048, generator=g, device=device)
        y = torch.randn(batch, 2048, generator=gy, device=device)
        return x, y


class LargeTransformer(nn.Module):
    name = "large"

    def __init__(self, d_model=1024, nhead=16, nlayers=6, ffn=4096):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ffn,
            batch_first=True,
            dropout=0.0,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x):
        return self.out(self.encoder(x)).mean(dim=1)

    @staticmethod
    def make_batch(rank, device, batch=16, seq=128, d_model=1024):
        g = torch.Generator(device=device).manual_seed(SEED + rank)
        gy = torch.Generator(device=device).manual_seed(SEED + 9999)
        x = torch.randn(batch, seq, d_model, generator=g, device=device)
        y = torch.randn(batch, d_model, generator=gy, device=device)
        return x, y


def make_model(size: str) -> nn.Module:
    if size == "tiny":
        return TinyMLP()
    if size == "mid":
        return MidMLP()
    if size == "large":
        return LargeTransformer()
    raise ValueError(f"unknown model size: {size!r}")


def make_model_batch(model: nn.Module, rank: int, device, batch: int):
    return type(model).make_batch(rank, device, batch)


def model_param_bytes(model: nn.Module) -> int:
    return sum(p.numel() * p.element_size() for p in model.parameters())


def total_train_steps(cfg: RunCfg) -> int:
    return cfg.n_warmup + cfg.n_before + cfg.n_after


def first_fault_step(cfg: RunCfg) -> int:
    return cfg.n_warmup + cfg.n_before


def free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def event_path(work_dir: str | Path, rank: int) -> Path:
    return Path(work_dir) / f"rank_{rank}.jsonl"


def status_path(work_dir: str | Path, rank: int) -> Path:
    return Path(work_dir) / f"rank_{rank}_status.json"


def atomic_write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as fh:
        json.dump(payload, fh)
    tmp.replace(path)


class EventWriter:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, sort_keys=True)
        with self._lock:
            with self.path.open("a") as fh:
                fh.write(line)
                fh.write("\n")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _sample_nvidia_smi() -> Optional[list[dict[str, int]]]:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if out.returncode != 0:
            return None
        rows = []
        for line in out.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 3:
                continue
            try:
                rows.append(
                    {
                        "gpu": int(parts[0]),
                        "util_pct": int(parts[1]),
                        "mem_mib": int(parts[2]),
                    }
                )
            except ValueError:
                continue
        return rows
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None


class FileUtilSampler:
    def __init__(self, writer: EventWriter, rank: int, period_s: float = 0.1):
        self.writer = writer
        self.rank = rank
        self.period_s = period_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _loop(self):
        while not self._stop.is_set():
            rows = _sample_nvidia_smi()
            if rows is not None:
                self.writer.write(
                    {"event": "util", "rank": self.rank, "t": time.time(), "rows": rows}
                )
            self._stop.wait(self.period_s)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


class UtilSampler:
    def __init__(self, period_s: float = 0.1):
        self.period_s = period_s
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t0 = 0.0

    def _loop(self):
        while not self._stop.is_set():
            rows = _sample_nvidia_smi()
            if rows is not None:
                self.samples.append({"t_s": time.perf_counter() - self._t0, "rows": rows})
            self._stop.wait(self.period_s)

    def start(self) -> None:
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> list[dict[str, Any]]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        return self.samples
