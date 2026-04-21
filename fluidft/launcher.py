"""Elastic launcher for fluidft -- dynamic Join via a spare-rank pool.

Background
==========

PyTorch's `torch.distributed.elastic.LocalElasticAgent` (the engine behind
`torchrun --max-restarts=N`) handles dynamic membership by *restarting all
workers* when membership changes. That round-trip costs hundreds of ms even
on the happy path and discards every in-process PG handle, every CUDA
allocator pool, and every loaded model state. For fluidft, where the whole
thesis is "transitions are cheap", restart-on-Join is a non-starter.

NVRx's `ft_launcher` does the same thing for the same reason.

Approach
========

We use the spare-rank pool pattern (also used by Meta TorchFT internally):

  1. At startup we spawn N_MAX worker processes -- the *physical* world.
     They all call `init_process_group(world_size=N_MAX)` so PyTorch's
     global PG state never changes during the run.

  2. Of the N_MAX workers, only k <= N_MAX are *logically active*. The
     active subgroup is a `dist.new_group` (or `dist.split_group` on
     Hopper) over the active ranks. Spare workers participate only in
     liveness collectives.

  3. When a `Join` event fires, the next spare is activated: it is added
     to the active subgroup (via a fresh split_group), and the planner
     produces a `Grow` plan whose runtime ops cross-mesh-redistribute the
     model state to it (using the bridge-PG patch).

  4. When `NodeLoss` fires, the dropped rank stays alive as a "rejected"
     spare, and the active subgroup shrinks via the existing DropUnit /
     Shrink machinery.

This gives us:
  - True dynamic activation cost (no process restart, no NCCL teardown).
  - The maximum world is bounded by N_MAX, but in practice the operator
    sets N_MAX = N_active + a few; the marginal cost of a spare is one
    idle process and the GPU memory the user permits.
  - Compatibility with `torchrun` and NVRx's `ft_launcher`: both can be
    used to spawn the N_MAX physical processes; the activation logic
    runs inside each worker.

Typical use::

    sup = SparePoolLauncher(
        worker_fn=my_training_loop,
        n_max=8,               # spawn 8 physical workers
        n_initial_active=4,    # only 4 are active at start
    )
    sup.start()
    # ... in another thread / signal handler ...
    sup.request_join()         # activates one spare
    sup.request_drop(rank=2)   # demotes rank 2 to spare
    sup.wait()                 # join workers when done

The supervisor uses a multiprocessing.Manager Queue to deliver
control messages to the workers; each worker polls the queue between
training steps and calls into a `RoleArbiter` to perform the activation
or drop. See `examples/dp_grow.py` for a complete end-to-end demo.
"""
from __future__ import annotations

import logging
import multiprocessing as _mp
import socket
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

log = logging.getLogger("fluidft.launcher")


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@dataclass
class JoinRequest:
    """Control message: activate one currently-spare rank."""

    request_id: int
    target_rank: Optional[int] = None  # if None, the worker picks


@dataclass
class DropRequest:
    """Control message: demote an active rank back to spare (or kill)."""

    request_id: int
    target_rank: int
    kill: bool = False  # if True, the worker exits; otherwise it parks


@dataclass
class StopRequest:
    """Control message: shut everything down cleanly."""

    request_id: int


class RoleArbiter:
    """Per-worker helper: tracks whether this rank is active or spare, and
    swaps the active subgroup when a control message says so.

    The arbiter is created inside each worker process (after
    `init_process_group`) and consulted between training steps. It owns:

      - `self.active_pg`: the current active subgroup (a ProcessGroup)
      - `self.active_ranks`: the list of physical ranks currently active
      - `self.am_active`: bool

    It exposes:

      - `process_control(msg)`: handle a JoinRequest / DropRequest, possibly
        rebuild active_pg via split_group.
      - `bridge_pg(...)`: build a bridge PG spanning the union of the old
        active subgroup and a newly-joined rank, for the cross-mesh
        redistribute.
    """

    def __init__(
        self,
        physical_rank: int,
        n_max: int,
        active_ranks: list[int],
        *,
        backend: str = "gloo",
    ) -> None:
        import torch.distributed as dist

        self.physical_rank = physical_rank
        self.n_max = n_max
        self.active_ranks = sorted(active_ranks)
        self.am_active = physical_rank in self.active_ranks
        self.backend = backend
        # Build the initial active subgroup. All N_MAX ranks must
        # participate in the new_group call (collective).
        self.active_pg = dist.new_group(
            ranks=self.active_ranks, backend=backend,
        )
        self._epoch = 0
        log.info(
            f"[rank {physical_rank}] arbiter initialized: "
            f"active_ranks={self.active_ranks}, am_active={self.am_active}"
        )

    def process_control(self, msg) -> tuple[str, list[int], list[int]]:
        """Handle a control message; return (action, before, after) where
        before/after are the active rank lists. All N_MAX ranks must call
        this in lockstep -- it executes a collective `new_group`.
        """
        before = list(self.active_ranks)
        if isinstance(msg, JoinRequest):
            self._handle_join(msg)
            return ("join", before, list(self.active_ranks))
        if isinstance(msg, DropRequest):
            self._handle_drop(msg)
            return ("drop", before, list(self.active_ranks))
        if isinstance(msg, StopRequest):
            return ("stop", before, before)
        raise ValueError(f"unknown control message: {type(msg).__name__}")

    def _handle_join(self, msg: JoinRequest) -> None:
        import torch.distributed as dist

        # Pick target: if specified, use it; else pick the lowest-ranked
        # spare. All ranks compute the same value deterministically.
        if msg.target_rank is not None:
            target = msg.target_rank
        else:
            spares = sorted(set(range(self.n_max)) - set(self.active_ranks))
            if not spares:
                log.warning("[rank %d] join requested but no spares available",
                            self.physical_rank)
                return
            target = spares[0]
        if target in self.active_ranks:
            log.warning("[rank %d] join target %d is already active",
                        self.physical_rank, target)
            return
        # Build the new active subgroup. All N_MAX ranks must call this.
        new_active = sorted(self.active_ranks + [target])
        new_pg = dist.new_group(ranks=new_active, backend=self.backend)
        self.active_ranks = new_active
        self.active_pg = new_pg
        self.am_active = self.physical_rank in new_active
        self._epoch += 1
        log.info(
            f"[rank {self.physical_rank}] join: target={target}, "
            f"new active_ranks={self.active_ranks}, am_active={self.am_active}"
        )

    def _handle_drop(self, msg: DropRequest) -> None:
        import torch.distributed as dist

        if msg.target_rank not in self.active_ranks:
            log.warning("[rank %d] drop target %d is not active",
                        self.physical_rank, msg.target_rank)
            return
        new_active = [r for r in self.active_ranks if r != msg.target_rank]
        new_pg = dist.new_group(ranks=new_active, backend=self.backend)
        self.active_ranks = new_active
        self.active_pg = new_pg
        self.am_active = self.physical_rank in new_active
        self._epoch += 1
        log.info(
            f"[rank {self.physical_rank}] drop: target={msg.target_rank}, "
            f"new active_ranks={self.active_ranks}, am_active={self.am_active}"
        )

    def build_bridge_pg(self, target_rank: int):
        """Build a bridge PG = (current active union {target_rank}). All
        N_MAX ranks must call this; bridge participants are returned.
        """
        import torch.distributed as dist

        union = sorted(set(self.active_ranks + [target_rank]))
        bridge = dist.new_group(ranks=union, backend=self.backend)
        return bridge, union


class SparePoolLauncher:
    """Spawns N_MAX worker processes; the user's worker_fn receives a
    `LauncherCtx` from which it reads control messages and queries the
    RoleArbiter.

    The supervisor lives in the parent process. It exposes
    `request_join()` / `request_drop()` methods that are thread-safe and
    can be triggered from a signal handler, an HTTP endpoint, or directly
    from a test script.

    Each worker_fn is invoked as ``worker_fn(ctx)`` where ``ctx`` has:
      - ctx.rank: physical rank (0..n_max-1)
      - ctx.world_size: n_max
      - ctx.master_addr, ctx.master_port: for init_process_group
      - ctx.poll_control(): returns the next control message, or None
      - ctx.activate_arbiter(active_ranks, backend): builds the RoleArbiter
        (call once after init_process_group)
    """

    def __init__(
        self,
        worker_fn: Callable[[Any], None],
        *,
        n_max: int,
        n_initial_active: int,
        backend: str = "gloo",
    ) -> None:
        if not (1 <= n_initial_active <= n_max):
            raise ValueError(
                f"n_initial_active ({n_initial_active}) must be in "
                f"[1, n_max={n_max}]"
            )
        self.worker_fn = worker_fn
        self.n_max = n_max
        self.n_initial_active = n_initial_active
        self.backend = backend
        self._ctx_mp = _mp.get_context("spawn")
        self._mgr = self._ctx_mp.Manager()
        self._control_qs: list = [self._mgr.Queue() for _ in range(n_max)]
        self._result_q = self._ctx_mp.Queue()
        self._procs: list[_mp.Process] = []
        self._next_req_id = 0
        self._port: Optional[int] = None

    def start(self) -> None:
        self._port = _free_port()
        active_ranks = list(range(self.n_initial_active))
        for rank in range(self.n_max):
            ctx = LauncherCtx(
                rank=rank,
                world_size=self.n_max,
                master_addr="127.0.0.1",
                master_port=self._port,
                control_q=self._control_qs[rank],
                result_q=self._result_q,
                initial_active_ranks=active_ranks,
                backend=self.backend,
            )
            p = self._ctx_mp.Process(
                target=_worker_entrypoint,
                args=(self.worker_fn, ctx),
                name=f"fluidft-worker-{rank}",
            )
            p.start()
            self._procs.append(p)
        log.info(f"SparePoolLauncher: spawned {self.n_max} workers "
                 f"(initial_active={active_ranks})")

    def request_join(self, target_rank: Optional[int] = None) -> int:
        """Broadcast a JoinRequest to every worker (each will run the
        collective new_group). Returns the request ID for tracking.
        """
        req_id = self._next_req_id
        self._next_req_id += 1
        req = JoinRequest(request_id=req_id, target_rank=target_rank)
        for q in self._control_qs:
            q.put(req)
        return req_id

    def request_drop(self, target_rank: int, *, kill: bool = False) -> int:
        req_id = self._next_req_id
        self._next_req_id += 1
        req = DropRequest(
            request_id=req_id, target_rank=target_rank, kill=kill,
        )
        for q in self._control_qs:
            q.put(req)
        return req_id

    def request_stop(self) -> int:
        req_id = self._next_req_id
        self._next_req_id += 1
        for q in self._control_qs:
            q.put(StopRequest(request_id=req_id))
        return req_id

    def wait(self, timeout: Optional[float] = None) -> list:
        """Wait for all workers to finish; return their result-queue payloads."""
        deadline = time.time() + timeout if timeout else None
        for p in self._procs:
            t = max(0.1, deadline - time.time()) if deadline else None
            p.join(timeout=t)
        for p in self._procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
        results = []
        while not self._result_q.empty():
            results.append(self._result_q.get())
        return results

    def gather_results(self) -> list:
        """Drain the result queue without joining (used during the run)."""
        out = []
        while not self._result_q.empty():
            out.append(self._result_q.get())
        return out


@dataclass
class LauncherCtx:
    """The handle each worker_fn receives."""

    rank: int
    world_size: int
    master_addr: str
    master_port: int
    control_q: Any
    result_q: Any
    initial_active_ranks: list
    backend: str

    def poll_control(self, timeout: float = 0.0):
        """Non-blocking by default. Returns the next control message or None."""
        try:
            return self.control_q.get(timeout=timeout)
        except Exception:
            return None

    def report(self, payload) -> None:
        self.result_q.put({"rank": self.rank, **payload})

    def activate_arbiter(self, backend: Optional[str] = None) -> RoleArbiter:
        return RoleArbiter(
            physical_rank=self.rank,
            n_max=self.world_size,
            active_ranks=self.initial_active_ranks,
            backend=backend or self.backend,
        )


def _worker_entrypoint(worker_fn, ctx: "LauncherCtx") -> None:
    import os

    os.environ.setdefault("MASTER_ADDR", ctx.master_addr)
    os.environ.setdefault("MASTER_PORT", str(ctx.master_port))
    os.environ.setdefault("RANK", str(ctx.rank))
    os.environ.setdefault("WORLD_SIZE", str(ctx.world_size))
    try:
        worker_fn(ctx)
    except Exception as exc:
        import traceback

        ctx.result_q.put({
            "rank": ctx.rank,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "tb": traceback.format_exc(),
        })


__all__ = [
    "SparePoolLauncher",
    "LauncherCtx",
    "RoleArbiter",
    "JoinRequest",
    "DropRequest",
    "StopRequest",
]
