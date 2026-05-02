"""Peer-to-peer shard copy primitives (`liverecovery.md` §11/§12 staging).

These helpers issue NCCL `send`/`recv` calls between two specific ranks. They
are invoked by the recovery executor during the STAGED phase to materialize
peer-replica shards onto the target rank (a leased spare or a survivor of a
reshape).

The helpers are best-effort and degrade gracefully when `torch.distributed` is
not available — the executor records the op as ``recorded`` and the planner
re-runs the job from a checkpoint.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Iterable

logger = logging.getLogger(__name__)


@dataclass
class PeerTransferReport:
    bytes_moved: int = 0
    tensors_moved: int = 0
    wall_s: float = 0.0
    skipped: int = 0
    errors: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.errors is None:
            self.errors = []

    def as_dict(self) -> dict[str, Any]:
        return {
            "bytes_moved": int(self.bytes_moved),
            "tensors_moved": int(self.tensors_moved),
            "wall_s": float(self.wall_s),
            "skipped": int(self.skipped),
            "errors": list(self.errors),
        }


def _torch():
    try:
        import torch
        import torch.distributed as dist
    except Exception as exc:  # pragma: no cover - env without torch
        raise RuntimeError(f"torch.distributed unavailable: {exc}")
    return torch, dist


def _named_param(model, fqn: str):
    parts = fqn.split(".")
    obj = model
    for part in parts[:-1]:
        if hasattr(obj, part):
            obj = getattr(obj, part)
        else:
            return None
    leaf = parts[-1]
    target = getattr(obj, leaf, None)
    return target


def copy_shard_peer(
    *,
    model,
    optimizer,
    src_rank: int,
    dst_rank: int,
    rank: int,
    fqns: Iterable[str] | None = None,
    include_optimizer: bool = True,
    group=None,
) -> PeerTransferReport:
    """Copy entire local-shard tensors from `src_rank` to `dst_rank`.

    Used by Case A (same-shape swap). Both src and dst hold the *same* TP
    coordinate, so the receiver's tensor shape equals the sender's shape;
    we just send/recv the buffer.
    """

    torch, dist = _torch()
    report = PeerTransferReport()
    if not dist.is_available() or not dist.is_initialized():
        report.errors.append("torch.distributed not initialized")
        return report

    target = getattr(model, "module", model) if model is not None else None
    if target is None and fqns is None:
        report.errors.append("model is None and no fqns supplied")
        return report

    selected = list(fqns) if fqns is not None else [n for n, _ in target.named_parameters()]
    t0 = time.perf_counter()
    for fqn in selected:
        param = _named_param(target, fqn) if target is not None else None
        if param is None:
            report.skipped += 1
            continue
        tensor = param.data if hasattr(param, "data") else param
        # DTensor: use the local shard
        if hasattr(tensor, "to_local"):
            try:
                tensor = tensor.to_local()
            except Exception:
                pass
        if rank == src_rank:
            dist.send(tensor.contiguous(), dst=dst_rank, group=group)
        elif rank == dst_rank:
            dist.recv(tensor, src=src_rank, group=group)
        else:
            continue
        report.tensors_moved += 1
        report.bytes_moved += int(tensor.numel() * tensor.element_size())

    if include_optimizer and optimizer is not None and target is not None:
        for fqn in selected:
            param = _named_param(target, fqn)
            if param is None:
                continue
            opt_state = optimizer.state.get(param)
            if not opt_state:
                continue
            for slot_name in ("exp_avg", "exp_avg_sq"):
                slot = opt_state.get(slot_name)
                if slot is None:
                    continue
                slot_t = slot
                if hasattr(slot_t, "to_local"):
                    try:
                        slot_t = slot_t.to_local()
                    except Exception:
                        pass
                if rank == src_rank:
                    dist.send(slot_t.contiguous(), dst=dst_rank, group=group)
                elif rank == dst_rank:
                    dist.recv(slot_t, src=src_rank, group=group)
                if rank in (src_rank, dst_rank):
                    report.tensors_moved += 1
                    report.bytes_moved += int(slot_t.numel() * slot_t.element_size())
            step = opt_state.get("step")
            if step is not None and rank in (src_rank, dst_rank):
                if torch.is_tensor(step):
                    if rank == src_rank:
                        dist.send(step.contiguous(), dst=dst_rank, group=group)
                    elif rank == dst_rank:
                        dist.recv(step, src=src_rank, group=group)
                else:
                    # scalar; broadcast-style via small tensor
                    buf = torch.tensor([float(step)], dtype=torch.float64,
                                       device=getattr(param, "device", "cpu"))
                    if rank == src_rank:
                        dist.send(buf, dst=dst_rank, group=group)
                    elif rank == dst_rank:
                        dist.recv(buf, src=src_rank, group=group)
                        opt_state["step"] = float(buf.item())
                if rank in (src_rank, dst_rank):
                    report.bytes_moved += 8
    report.wall_s = time.perf_counter() - t0
    return report


def copy_slice_peer(
    *,
    model,
    optimizer,
    rank: int,
    src_rank: int,
    dst_rank: int,
    fqn: str,
    shard_dim: int,
    src_offset: int,
    dst_offset: int,
    length: int,
    include_optimizer: bool = True,
    group=None,
) -> PeerTransferReport:
    """Copy one slice along `shard_dim` from `src_rank` (offset `src_offset`)
    into `dst_rank` (offset `dst_offset`). Used by Case B reduced-shape repair.

    Requires both ranks to have a tensor named `fqn` whose first axis (after
    `shard_dim`) is large enough to hold the slice.
    """

    torch, dist = _torch()
    report = PeerTransferReport()
    if not dist.is_available() or not dist.is_initialized():
        report.errors.append("torch.distributed not initialized")
        return report
    if rank not in (src_rank, dst_rank):
        return report

    target = getattr(model, "module", model)
    param = _named_param(target, fqn)
    if param is None:
        report.errors.append(f"missing fqn: {fqn}")
        return report
    tensor = param.data if hasattr(param, "data") else param
    if hasattr(tensor, "to_local"):
        try:
            tensor = tensor.to_local()
        except Exception:
            pass
    if shard_dim < 0 or shard_dim >= tensor.dim():
        report.errors.append(f"invalid shard_dim {shard_dim} for shape {tuple(tensor.shape)}")
        return report

    t0 = time.perf_counter()
    if rank == src_rank:
        s = [slice(None)] * tensor.dim()
        s[shard_dim] = slice(int(src_offset), int(src_offset) + int(length))
        chunk = tensor[tuple(s)].contiguous().clone()
        dist.send(chunk, dst=dst_rank, group=group)
    else:  # dst_rank
        shape = list(tensor.shape)
        shape[shard_dim] = int(length)
        buf = torch.empty(*shape, dtype=tensor.dtype, device=tensor.device)
        dist.recv(buf, src=src_rank, group=group)
        s = [slice(None)] * tensor.dim()
        s[shard_dim] = slice(int(dst_offset), int(dst_offset) + int(length))
        with torch.no_grad():
            tensor[tuple(s)].copy_(buf)
    report.tensors_moved += 1
    report.bytes_moved += int(int(length) * tensor[tuple([slice(None)] * shard_dim + [0])].element_size())

    if include_optimizer and optimizer is not None:
        opt_state = optimizer.state.get(param)
        if opt_state:
            for slot_name in ("exp_avg", "exp_avg_sq"):
                slot = opt_state.get(slot_name)
                if slot is None:
                    continue
                slot_t = slot
                if hasattr(slot_t, "to_local"):
                    try:
                        slot_t = slot_t.to_local()
                    except Exception:
                        pass
                if rank == src_rank:
                    s = [slice(None)] * slot_t.dim()
                    s[shard_dim] = slice(int(src_offset), int(src_offset) + int(length))
                    chunk = slot_t[tuple(s)].contiguous().clone()
                    dist.send(chunk, dst=dst_rank, group=group)
                else:
                    shape = list(slot_t.shape)
                    shape[shard_dim] = int(length)
                    buf = torch.empty(*shape, dtype=slot_t.dtype, device=slot_t.device)
                    dist.recv(buf, src=src_rank, group=group)
                    s = [slice(None)] * slot_t.dim()
                    s[shard_dim] = slice(int(dst_offset), int(dst_offset) + int(length))
                    with torch.no_grad():
                        slot_t[tuple(s)].copy_(buf)
                report.tensors_moved += 1
                report.bytes_moved += int(int(length) * slot_t[0].element_size())
    report.wall_s = time.perf_counter() - t0
    return report


def execute_reshard_slice_moves(
    *,
    model,
    optimizer,
    rank: int,
    moves,
    include_optimizer: bool = True,
    group=None,
) -> PeerTransferReport:
    """Execute a sequence of `SliceMove`s (heterogeneous_tp.SliceMove)."""
    aggregate = PeerTransferReport()
    for move in moves:
        report = copy_slice_peer(
            model=model,
            optimizer=optimizer,
            rank=rank,
            src_rank=int(move.src_rank),
            dst_rank=int(move.dst_rank),
            fqn=str(move.fqn),
            shard_dim=int(move.shard_dim),
            src_offset=int(move.src_offset_in_source),
            dst_offset=int(move.dst_offset_in_target),
            length=int(move.global_interval[1] - move.global_interval[0]),
            include_optimizer=include_optimizer,
            group=group,
        )
        aggregate.bytes_moved += report.bytes_moved
        aggregate.tensors_moved += report.tensors_moved
        aggregate.wall_s += report.wall_s
        aggregate.skipped += report.skipped
        aggregate.errors.extend(report.errors)
    return aggregate


__all__ = [
    "PeerTransferReport",
    "copy_shard_peer",
    "copy_slice_peer",
    "execute_reshard_slice_moves",
]
