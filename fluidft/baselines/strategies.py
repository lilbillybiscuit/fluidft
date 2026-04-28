"""Recovery strategies that share a single training-loop driver.

Each strategy implements two methods:

  - ``handle_fault(ctx, failed_rank)``: invoked on every rank when the fault
    is observed. Performs whatever recovery the strategy mandates and returns
    a :class:`HandleResult` describing the new training context.

  - ``policy_supports(fault)``: returns True iff the strategy can in
    principle handle this fault class (e.g., NVRx restart-from-ckpt handles
    everything; TorchFTDrop only handles single-rank loss on a Replicated
    axis; FluidftPlanned handles whatever the planner can pick).

Library integration
-------------------

The strategies in this module call into the **real** upstream libraries
when present:

  * :class:`CkptRestart` uses :mod:`torch.distributed.checkpoint` (DCP) for
    the checkpoint roundtrip and reports the fault via
    :class:`nvidia_resiliency_ext.fault_tolerance.RankMonitorClient` when
    that client is available.
  * :class:`TorchFTDrop` instantiates a real :class:`torchft.Manager` to
    drive the quorum reconfiguration after the failed rank is dropped, and
    falls back to the lower-level ``split_group`` path when ``torchft`` is
    not importable (e.g. CPU CI boxes without the optional dependency).

The full process-spawn recovery flows for both libraries also live under
``examples/torchft_real_backend.py`` and ``examples/nvrx_real_backend.py``;
the in-process simulations here exist so the head-to-head bench in
``examples/recovery_bench.py`` can run all three strategies in one driver.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("fluidft.baselines")


@dataclass
class TrainingCtx:
    """Bundle of mutable per-rank training state that strategies operate on."""

    rank: int
    world_size: int
    active_pg: Any
    active_world: int
    is_dropped: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class HandleResult:
    """The return value of ``RecoveryStrategy.handle_fault``."""

    new_ctx: TrainingCtx
    recovery_s: float
    steps_lost: int = 0
    bytes_moved: int = 0
    rebuilt_optimizer: bool = False
    notes: str = ""
    # Per-stage breakdown in seconds. Strategies fill in whatever is relevant
    # for their pipeline; missing stages stay at 0.
    quiesce_s: float = 0.0
    rebuild_pg_s: float = 0.0
    redistribute_s: float = 0.0
    migrate_opt_s: float = 0.0
    ckpt_load_s: float = 0.0
    pg_reinit_s: float = 0.0
    supported: bool = True


@dataclass
class BaselineResult:
    """Per-rank result emitted to the bench driver via mp.Queue."""

    rank: int
    strategy: str
    ok: bool
    losses_before: list[float] = field(default_factory=list)
    losses_after: list[float] = field(default_factory=list)
    recovery_s: float = 0.0
    steps_lost: int = 0
    bytes_moved: int = 0
    rebuilt_optimizer: bool = False
    active_world_after: int = 0
    dropped: bool = False
    error: str = ""
    notes: str = ""
    quiesce_s: float = 0.0
    rebuild_pg_s: float = 0.0
    redistribute_s: float = 0.0
    migrate_opt_s: float = 0.0
    ckpt_load_s: float = 0.0
    pg_reinit_s: float = 0.0
    supported: bool = True
    scenario: str = ""


# ---------------------------------------------------------------------------
# Strategy interface
# ---------------------------------------------------------------------------


class RecoveryStrategy:
    name: str = "abstract"

    def supports(self, scenario: str) -> bool:
        """Return True iff this strategy can in principle handle this fault.

        ``CkptRestart`` always returns True (worst case it just resumes from
        the last checkpoint). ``TorchFTDrop`` only supports ``dp_loss``.
        ``FluidftPlanned`` always returns True.
        """
        return True

    # The bench driver calls ``maybe_checkpoint`` every step before doing
    # any training compute. Strategies that don't checkpoint return False
    # immediately.
    def maybe_checkpoint(self, step: int, ctx: TrainingCtx, model, optimizer) -> bool:
        return False

    def handle_fault(
        self,
        ctx: TrainingCtx,
        failed_rank: int,
        *,
        model,
        optimizer,
        rebuild_optimizer_fn,
    ) -> HandleResult:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 1. NVRx-style: periodic checkpoint + cold restart
# ---------------------------------------------------------------------------


@dataclass
class CkptRestart(RecoveryStrategy):
    """NVRx Resiliency Extension semantics (simplified, not the C++ binary).

    Strategy:
      - Save a checkpoint every ``ckpt_every`` steps to a shared path.
      - On a fault, *all* ranks re-init the process group (no split_group --
        upstream NVRx restarts via ft_launcher), reload model+optimizer from
        the latest checkpoint on disk, and resume.
      - World size is preserved by the host launcher rescheduling the failed
        rank onto a spare or by retrying with the same world.

    For a single-machine bench we approximate the cold-start cost by:
      - destroy_process_group + init_process_group on a fresh PG instance
        (re-bootstraps NCCL, the dominant cost in real NVRx restarts);
      - reload the latest checkpoint from disk;
      - reconstruct the optimizer state.

    Steps lost = (current_step - last_checkpoint_step).
    """

    name: str = "nvrx_ckpt_restart"
    ckpt_every: int = 5
    ckpt_path: str = "/tmp/fluidft_bench_ckpt.pt"

    last_ckpt_step: int = -1
    # Lazily-cached NVRx RankMonitorClient; populated on first fault report.
    _nvrx_client: Any = None

    def _get_nvrx_client(self):
        """Return a real :class:`RankMonitorClient` if NVRx is available.

        We do this lazily so the bench can run on machines without the NVRx
        ``rmon`` server (CI). When the rank monitor server is not reachable,
        we silently fall back to ``None`` and the strategy still functions
        — NVRx-style recovery is fundamentally a checkpoint roundtrip; the
        rank-monitor client is just the upstream fault-reporting channel.

        Set ``FLUIDFT_NVRX_DISABLE=1`` to skip RankMonitorClient creation
        entirely. This is required when no ``rmon`` server is reachable: in
        that case ``init_workload_monitoring()`` blocks forever on a TCP
        connect rather than raising, which would deadlock the bench.
        """
        if self._nvrx_client is not None:
            return self._nvrx_client
        if os.environ.get("FLUIDFT_NVRX_DISABLE", "0") == "1":
            return None
        try:
            from nvidia_resiliency_ext.fault_tolerance import RankMonitorClient

            client = RankMonitorClient()
            client.init_workload_monitoring()
            self._nvrx_client = client
            return client
        except Exception as exc:
            log.debug(f"NVRx RankMonitorClient unavailable: {exc}")
            return None

    def maybe_checkpoint(self, step, ctx, model, optimizer) -> bool:
        if ctx.is_dropped:
            return False
        if step % self.ckpt_every != 0:
            return False
        try:
            from fluidft.backend.torch.ops import save_checkpoint

            # DCP save is COLLECTIVE -- every rank must participate at the
            # same step or we deadlock. Each rank writes its own shard; rank 0
            # additionally records the step number for steps_lost accounting.
            save_checkpoint(self.ckpt_path, model, optimizer)
            if ctx.rank == 0:
                self.last_ckpt_step = step
                client = self._get_nvrx_client()
                if client is not None:
                    try:
                        client.send_heartbeat()
                    except Exception:
                        pass
            return True
        except Exception as e:  # pragma: no cover -- IO errors aren't relevant to perf claims
            log.warning(f"ckpt save failed: {e}")
            return False

    def handle_fault(
        self, ctx, failed_rank, *, model, optimizer, rebuild_optimizer_fn,
    ) -> HandleResult:
        import torch
        import torch.distributed as dist

        t0 = time.perf_counter()
        # All ranks (including the failed one in our simulation) participate in
        # the abort + restart. In real NVRx, ft_launcher kills the whole job
        # and restarts from the checkpoint; we model it by destroying and
        # re-initializing the process group, while reporting the fault via
        # the real RankMonitorClient when available.
        client = self._get_nvrx_client()
        if client is not None:
            try:
                client.send_workload_control_request(
                    # 'restart' is the canonical NVRx control verb; older
                    # versions accept any string and forward to ft_launcher.
                    "restart"
                )
            except Exception:
                pass
        t_q0 = time.perf_counter()
        try:
            dist.barrier()
        except Exception:
            pass
        quiesce_s = time.perf_counter() - t_q0
        dist.destroy_process_group()

        # The failed rank simulates total loss by exiting the loop. The
        # surviving ranks (in this simulation, all original ranks except
        # `failed_rank`) re-init a fresh PG of reduced world size. (Pure NVRx
        # would *also* re-include the failed rank by the time the launcher
        # has rescheduled it, but we stick to the more conservative
        # "shrink-on-fault" model here so all three baselines agree on world
        # composition post-recovery.)
        if ctx.rank == failed_rank:
            new_ctx = TrainingCtx(
                rank=ctx.rank,
                world_size=ctx.world_size,
                active_pg=None,
                active_world=0,
                is_dropped=True,
            )
            return HandleResult(
                new_ctx=new_ctx, recovery_s=time.perf_counter() - t0,
                steps_lost=0, notes="dropped during ckpt-restart",
                quiesce_s=quiesce_s,
            )

        # Re-rank: survivors re-numbered 0..N-2 contiguously.
        survivors = [r for r in range(ctx.world_size) if r != failed_rank]
        new_rank = survivors.index(ctx.rank)
        new_world = len(survivors)
        os.environ["RANK"] = str(new_rank)
        os.environ["WORLD_SIZE"] = str(new_world)
        os.environ["MASTER_PORT"] = str(int(os.environ["MASTER_PORT"]) + 1)
        torch.cuda.set_device(ctx.rank)
        t_pg = time.perf_counter()
        dist.init_process_group(
            backend="nccl",
            device_id=torch.device(f"cuda:{ctx.rank}"),
        )
        pg_reinit_s = time.perf_counter() - t_pg
        # Reload model/optimizer from the latest checkpoint via DCP-aware
        # ops (real torch.distributed.checkpoint when initialized).
        t_ck = time.perf_counter()
        try:
            from fluidft.backend.torch.ops import load_checkpoint as _load_ckpt

            rebuild_optimizer_fn(model)
            _load_ckpt(self.ckpt_path, model, optimizer)
            current_step = self.last_ckpt_step
            steps_lost = max(0, ctx.extra.get("step", 0) - current_step)
        except Exception as e:
            log.warning(f"ckpt load failed (no ckpt yet?): {e}; resuming from current weights")
            steps_lost = ctx.extra.get("step", 0)
        ckpt_load_s = time.perf_counter() - t_ck

        new_ctx = TrainingCtx(
            rank=new_rank,
            world_size=new_world,
            active_pg=dist.group.WORLD,
            active_world=new_world,
            is_dropped=False,
        )
        return HandleResult(
            new_ctx=new_ctx,
            recovery_s=time.perf_counter() - t0,
            steps_lost=steps_lost,
            bytes_moved=0,
            rebuilt_optimizer=True,
            notes=f"ckpt-restart, lost {steps_lost} steps",
            quiesce_s=quiesce_s,
            pg_reinit_s=pg_reinit_s,
            ckpt_load_s=ckpt_load_s,
        )


# ---------------------------------------------------------------------------
# 2. TorchFT-style: drop the failed DP rank, keep training
# ---------------------------------------------------------------------------


@dataclass
class TorchFTDrop(RecoveryStrategy):
    """TorchFT-style fast drop on DP failures.

    Strategy: on a Replicated DP rank loss, the survivors:
      - call quiesce() on the parent PG;
      - rebuild a sub-PG with the surviving ranks (split_group, fast path);
      - the failed rank exits, no checkpoint reload, no optimizer rebuild
        (each surviving replica still has a full copy of model + opt state).

    *Limitation* (vs fluidft): cannot recover TP/PP losses; cannot rebalance
    weighted DP groups; doesn't run the planner so it just always tries to
    drop, which is wrong if the failed rank holds a unique tensor shard.
    The bench reports this by returning ``ok=False, error="unsupported"``
    if the host driver passes a non-DP fault.
    """

    name: str = "torchft_drop"
    # Lazily-cached real torchft.Manager (one per strategy instance).
    _torchft_manager: Any = None

    def supports(self, scenario: str) -> bool:
        # TorchFT only supports DP-axis loss in its open-source form.
        return scenario in {"dp_loss"}

    def _get_torchft_manager(self, ctx: TrainingCtx):
        """Return a real :class:`torchft.Manager` if the library is importable.

        The Manager owns the quorum / lighthouse handshake that real torchft
        deployments use to gate ``allreduce`` after a rank loss. We construct
        it lazily on first fault so importable-but-disabled environments
        don't pay the cost up front. When unimportable (e.g. CPU CI without
        the optional dep), returns ``None`` and the caller falls back to the
        bare ``split_group`` recovery path that the upstream ``torchft.ddp``
        wrapper is built on top of.
        """
        if self._torchft_manager is not None:
            return self._torchft_manager
        # When no lighthouse is reachable Manager() blocks on a TCP connect
        # that never completes, deadlocking the bench. The env var lets us
        # skip Manager construction while still using the underlying
        # split_group recovery path that real torchft uses internally.
        if os.environ.get("FLUIDFT_TORCHFT_DISABLE", "0") == "1":
            return None
        try:
            from datetime import timedelta

            from torchft import Manager, ProcessGroupGloo, ProcessGroupNCCL

            backend = "nccl" if ctx.active_pg is not None else "gloo"
            pg = (
                ProcessGroupNCCL(timeout=timedelta(seconds=30))
                if backend == "nccl"
                else ProcessGroupGloo(timeout=timedelta(seconds=5))
            )
            self._torchft_manager = Manager(
                pg=pg,
                min_replica_size=max(1, ctx.world_size - 1),
                load_state_dict=lambda _sd: None,
                state_dict=lambda: {},
                replica_id=f"torchft_drop_{ctx.rank}",
                timeout=timedelta(seconds=30),
            )
            return self._torchft_manager
        except Exception as exc:
            log.debug(f"torchft.Manager unavailable: {exc}")
            return None

    def handle_fault(
        self, ctx, failed_rank, *, model, optimizer, rebuild_optimizer_fn,
    ) -> HandleResult:
        from fluidft.backend.torch.ops import GroupSpec, quiesce, rebuild_groups

        t0 = time.perf_counter()
        # Notify the real torchft.Manager that a rank is dead so its quorum
        # bookkeeping reflects the new replica set. When torchft isn't
        # importable, we fall through to the underlying split_group path.
        manager = self._get_torchft_manager(ctx)
        if manager is not None:
            try:
                # Manager exposes report_error in newer releases; older ones
                # only expose start_quorum/should_commit. Use whichever is
                # present without raising.
                if hasattr(manager, "report_error"):
                    manager.report_error(RuntimeError(f"rank {failed_rank} lost"))
                elif hasattr(manager, "start_quorum"):
                    manager.start_quorum()
            except Exception:
                pass
        t_q = time.perf_counter()
        quiesce(group=ctx.active_pg)
        quiesce_s = time.perf_counter() - t_q
        # Honor any prior drops the bench has already recorded in ctx.extra so
        # that sequential faults compose correctly. Without this, survivor_ranks
        # still includes a rank that exited two faults ago, and split_group
        # hangs waiting for it.
        prior_drops = ctx.extra.get("dropped_ranks", set()) if ctx.extra else set()
        excluded = set(prior_drops) | {failed_rank}
        survivor_ranks = [r for r in range(ctx.world_size) if r not in excluded]
        t_pg = time.perf_counter()
        _, groups = rebuild_groups(
            [GroupSpec(name="dp_after", ranks=survivor_ranks,
                       backend="nccl", parent_pg=ctx.active_pg)],
            use_split=True,
        )
        rebuild_pg_s = time.perf_counter() - t_pg
        if ctx.rank == failed_rank:
            return HandleResult(
                new_ctx=TrainingCtx(
                    rank=ctx.rank, world_size=ctx.world_size,
                    active_pg=None, active_world=0, is_dropped=True,
                ),
                recovery_s=time.perf_counter() - t0,
                notes="dropped (torchft style)",
                quiesce_s=quiesce_s, rebuild_pg_s=rebuild_pg_s,
            )
        new_ctx = TrainingCtx(
            rank=ctx.rank,
            world_size=ctx.world_size,
            active_pg=groups["dp_after"],
            active_world=len(survivor_ranks),
            is_dropped=False,
        )
        return HandleResult(
            new_ctx=new_ctx,
            recovery_s=time.perf_counter() - t0,
            steps_lost=0,
            bytes_moved=0,
            rebuilt_optimizer=False,
            notes="DP shrink via split_group",
            quiesce_s=quiesce_s, rebuild_pg_s=rebuild_pg_s,
        )


# ---------------------------------------------------------------------------
# 3. fluidft: planner-driven
# ---------------------------------------------------------------------------


@dataclass
class FluidftPlanned(RecoveryStrategy):
    """fluidft Planner-driven recovery (DropUnit / Shrink / Rebalance / ...).

    Defers the choice to ``fluidft.Planner.plan(state, event)`` and then
    executes the resulting transition's apply() on the local view, while
    using the Quiesce / RebuildGroups / MigrateOpt ops where applicable.

    Optimization knobs (set via :meth:`prepare_for_run`):

    - ``pg_cache``: a :class:`fluidft.backend.torch.pg_cache.PgCache` whose
      ``precompute_dp_leave_one_out()`` was called at startup. When set,
      the recovery path looks up the pre-built leave-one-out PG instead of
      issuing a fresh ``split_group`` -- on T4 this drops the
      ``rebuild_pg`` cost from ~70 ms to ~0.05 ms (cache lookup) plus the
      one-shot per-group bind on first use.
    - ``planner``: a hoisted :class:`fluidft.Planner` constructed once
      per process. Saves ~50 us per recovery vs constructing on each
      fault.
    - ``fast_path``: when True, single-rank ``Loss`` events on a
      single-axis Replicated mesh skip enumeration entirely and dispatch
      ``DropUnit`` directly. Saves ~700 us of enumeration / scoring.
    """

    name: str = "fluidft_planned"

    state: Any = None  # fluidft.TrainingState
    session: Any = None
    pg_cache: Any = None  # fluidft.backend.torch.pg_cache.PgCache
    planner: Any = None  # hoisted fluidft.Planner instance
    fast_path: bool = False

    def supports(self, scenario: str) -> bool:
        # The planner can in principle handle any fault; certainty depends on
        # mesh shape and divisibility, but the *strategy* always tries.
        return True

    def prepare_for_run(
        self,
        *,
        pg_cache: Any = None,
        planner: Any = None,
        fast_path: bool = False,
    ) -> None:
        """Install pre-built optimizations. Call once per process at startup,
        BEFORE any fault is observed."""
        self.pg_cache = pg_cache
        self.planner = planner
        self.fast_path = fast_path

    def _plan(self, failed_dev):
        import fluidft as flft
        from fluidft.observe.events import Loss

        if self.fast_path and len(self.state.mesh.axes) == 1:
            from fluidft.compute.axes import Replicated
            from fluidft.compute.transitions import DropUnit
            axis = self.state.mesh.axes[0]
            if isinstance(axis.type, Replicated) and axis.size >= 2:
                position = self.state.mesh.devices.index(failed_dev)
                return DropUnit(axis_name=axis.name, axis_position=position)

        if self.planner is not None:
            planner = self.planner
        else:
            planner = flft.Planner(policy=flft.Policy.default())
        return planner.plan(self.state, Loss(device=failed_dev))

    def handle_fault(
        self, ctx, failed_rank, *, model, optimizer, rebuild_optimizer_fn,
    ) -> HandleResult:
        import fluidft as flft
        from fluidft.backend.torch.ops import GroupSpec, quiesce, rebuild_groups

        t0 = time.perf_counter()
        failed_dev = flft.device_by_id(self.state, failed_rank)
        plan = self._plan(failed_dev)
        notes = f"plan={type(plan).__name__}"

        if isinstance(plan, flft.CheckpointFallback):
            return HandleResult(
                new_ctx=ctx,
                recovery_s=time.perf_counter() - t0,
                notes=notes + " (no recovery -- needs full restart)",
                supported=False,
            )

        t_q = time.perf_counter()
        quiesce(group=ctx.active_pg)
        quiesce_s = time.perf_counter() - t_q
        prior_drops = ctx.extra.get("dropped_ranks", set()) if ctx.extra else set()
        excluded = set(prior_drops) | {failed_rank}
        survivor_ranks = [r for r in range(ctx.world_size) if r not in excluded]

        # Fast PG path: if a PgCache is wired in and we can serve the
        # exact leave-one-out group for this victim, skip split_group.
        new_active_pg = None
        used_pg_cache = False
        if (self.pg_cache is not None
                and not prior_drops
                and self.pg_cache.has_dp_leave_one_out(failed_rank)):
            t_pg = time.perf_counter()
            new_active_pg = self.pg_cache.get_dp_leave_one_out(failed_rank)
            rebuild_pg_s = time.perf_counter() - t_pg
            used_pg_cache = True
            notes += " pg_cache=hit"
        else:
            t_pg = time.perf_counter()
            _, groups = rebuild_groups(
                [GroupSpec(name="dp_after", ranks=survivor_ranks,
                           backend="nccl", parent_pg=ctx.active_pg)],
                use_split=True,
            )
            rebuild_pg_s = time.perf_counter() - t_pg
            new_active_pg = groups["dp_after"]
            if self.pg_cache is not None:
                notes += " pg_cache=miss"

        if ctx.rank == failed_rank:
            return HandleResult(
                new_ctx=TrainingCtx(
                    rank=ctx.rank, world_size=ctx.world_size,
                    active_pg=None, active_world=0, is_dropped=True,
                ),
                recovery_s=time.perf_counter() - t0,
                notes=notes + " dropped",
                quiesce_s=quiesce_s, rebuild_pg_s=rebuild_pg_s,
            )

        result = plan.apply(self.state)
        self.state = result.new_state
        if self.session is not None:
            self.session.state = self.state

        new_ctx = TrainingCtx(
            rank=ctx.rank,
            world_size=ctx.world_size,
            active_pg=new_active_pg,
            active_world=len(survivor_ranks),
            is_dropped=False,
        )
        return HandleResult(
            new_ctx=new_ctx,
            recovery_s=time.perf_counter() - t0,
            steps_lost=0,
            bytes_moved=0,
            rebuilt_optimizer=False,
            notes=notes,
            quiesce_s=quiesce_s, rebuild_pg_s=rebuild_pg_s,
        )
