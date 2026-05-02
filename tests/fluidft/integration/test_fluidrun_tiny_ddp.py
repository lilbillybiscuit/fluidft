from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]


def require_loopback_socket() -> None:
    try:
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
    except OSError as exc:
        pytest.skip(f"local socket launch unavailable: {exc}")
    finally:
        try:
            sock.close()
        except UnboundLocalError:
            pass


def test_fluidrun_two_rank_cpu_gloo_tiny_ddp_success(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_available():
        pytest.skip("torch.distributed is unavailable")
    if hasattr(torch.distributed, "is_gloo_available") and not torch.distributed.is_gloo_available():
        pytest.skip("torch.distributed gloo backend is unavailable")
    require_loopback_socket()

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}"
    env["OMP_NUM_THREADS"] = "1"

    command = [
        sys.executable,
        "-m",
        "fluidft.launcher.fluidrun",
        "--nproc-per-node",
        "2",
        "--job",
        "tiny-ddp-it",
        "--config",
        str(REPO_ROOT / "examples" / "tiny_ddp" / "policy.yaml"),
        sys.executable,
        str(REPO_ROOT / "examples" / "tiny_ddp" / "train.py"),
        "--steps",
        "2",
        "--checkpoint-every",
        "1000",
        "--checkpoint-dir",
        str(tmp_path / "ckpts"),
    ]
    try:
        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=60,
        )
    except OSError as exc:
        pytest.skip(f"local socket launch unavailable: {exc}")

    output = result.stdout
    socket_unavailable_markers = (
        "address already in use",
        "cannot assign requested address",
        "distributed package doesn't have gloo",
        "gloo is not available",
        "operation not permitted",
        "permission denied",
    )
    if result.returncode != 0 and any(marker in output.lower() for marker in socket_unavailable_markers):
        pytest.skip(f"local socket launch unavailable:\n{output}")

    assert result.returncode == 0, output
    assert "[rank 0] rank 0 complete" in output
    assert "[rank 1] rank 1 complete" in output
