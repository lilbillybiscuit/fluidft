"""Shared helpers for multi-process distributed tests.

Pattern: tests spawn N processes via torch.multiprocessing, each runs the test
body and asserts; assertion failures propagate via SystemExit code != 0 which
the parent collects.
"""

from __future__ import annotations

import os
import socket
from contextlib import closing


def free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def init_dist(rank: int, world_size: int, port: int, backend: str = "nccl") -> None:
    import torch
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")
    os.environ.setdefault("NCCL_DEBUG", "WARN")
    os.environ.setdefault("NCCL_NET_PLUGIN", "none")  # skip the broken aws-ofi
    if backend == "nccl":
        torch.cuda.set_device(rank)
    # Pass device_id so default PG has bound_device_id (required by split_group).
    if backend == "nccl":
        dist.init_process_group(
            backend=backend,
            rank=rank,
            world_size=world_size,
            device_id=torch.device("cuda", rank),
        )
    else:
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)


def cleanup_dist() -> None:
    import torch.distributed as dist

    if dist.is_initialized():
        dist.destroy_process_group()
