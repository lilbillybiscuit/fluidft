"""Qwen2.5 GSM8K SFT with FluidFT Session-driven recovery.

Run:
  torchrun --standalone --nproc-per-node=2 \
      examples/pytorch/11_qwen_fluidft.py --steps 20

The training loop does not choose when faults happen. It observes an
external coordinator at FluidFT boundaries and applies committed transitions
there.
"""

from __future__ import annotations

import argparse
import os
import queue
import re
import threading
import time

import torch
import torch.distributed as dist

import fluidft as flft
from fluidft.backend.runtime import BoundaryPhase, RecoveryEvent
from fluidft.backend.torch import FluidDDP, PyTorchBackend, state_from_module
from fluidft.control import RecoveryProposal
from fluidft.observe.planning import plan_loss_for_device_id
from qwen_sft_common import (
    LR,
    add_common_args,
    emit_control_event,
    init_runtime,
    load_model_and_data,
    make_batch,
    make_control_client,
    maybe_report_eval,
    poll_recovery_control_event,
    rank0_print,
    report_boundary_phase,
    report_recovery_event,
    report_step,
    shutdown_dist,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    return parser.parse_args()


def _active_data_rank(rank: int, active_ranks: list[int]) -> int:
    if rank not in active_ranks:
        return rank
    return active_ranks.index(rank)


class _RecoveryWatcher:
    """Poll recovery requests and committed transitions off the critical path."""

    def __init__(self, control, *, rank: int, after_seq: int) -> None:
        self.control = control
        self.rank = rank
        self.last_seq = after_seq
        self.interval = float(os.environ.get("FLUIDFT_CONTROL_WATCH_INTERVAL", "0.05"))
        self._events: queue.Queue[dict] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self.control.enabled:
            return
        self._thread = threading.Thread(
            target=self._run,
            name=f"fluidft-recovery-watch-r{self.rank}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.poll_once(blocking=False)
            self._stop.wait(self.interval)

    def poll_once(self, *, blocking: bool) -> dict | None:
        latest_seq, event = poll_recovery_control_event(
            self.control,
            after_seq=self.last_seq,
            rank=self.rank,
        )
        self.last_seq = latest_seq
        if event is not None:
            if blocking:
                return event
            self._events.put(event)
        return None

    def pop(self) -> dict | None:
        event = None
        while True:
            try:
                event = self._events.get_nowait()
            except queue.Empty:
                return event

    def wait(self, timeout_s: float) -> dict | None:
        deadline = time.time() + timeout_s
        while time.time() <= deadline:
            event = self.pop()
            if event is not None:
                return event
            event = self.poll_once(blocking=True)
            if event is not None:
                return event
            time.sleep(min(self.interval, max(0.0, deadline - time.time())))
        return None


def _snake_transition_name(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def main() -> None:
    args = parse_args()
    rank, local_rank, world, device = init_runtime()
    control = make_control_client(args)
    started = time.time()
    try:
        model, data, eval_data = load_model_and_data(args, rank, device, with_eval=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
        mesh = flft.init_typed_mesh(
            device_type=device.type,
            mesh_shape=(world,),
            mesh_dim_names=("dp",),
            mesh_dim_types=(flft.Replicated(),),
            devices=[
                flft.Device(id=i, type=device.type, mem=16 * 1024**3, flops=4e13, node_id=0)
                for i in range(world)
            ],
        )
        state = state_from_module(model, mesh, optimizer=optimizer)
        backend = PyTorchBackend(
            active_pg=dist.group.WORLD,
            active_ranks=list(range(world)),
            active_world=world,
            survivor_rebuild=True,
        )
        session = flft.Session(state=state, backend=backend)
        fluid_model = FluidDDP(
            model,
            backend=backend,
            device_ids=[local_rank] if device.type == "cuda" else None,
        )
        recovery_watcher = _RecoveryWatcher(
            control,
            rank=rank,
            after_seq=0,
        )
        ready_event = emit_control_event(
            control,
            "trainer_ready",
            rank=rank,
            framework="fluidft",
            world=world,
        )
        recovery_watcher.last_seq = int((ready_event or {}).get("seq", 0))
        recovery_watcher.start()
        exception_transition_wait_s = float(
            os.environ.get("FLUIDFT_EXCEPTION_TRANSITION_WAIT_SECONDS", "2.0")
        )
        boundary_sync_poll_s = float(
            os.environ.get("FLUIDFT_BOUNDARY_SYNC_POLL_SECONDS", "0.0")
        )
        applied_transition_ids: set[str] = set()

        def apply_committed_transition(event: dict, *, boundary_id: str, step: int) -> int:
            transition_id = str(event.get("transition_id", ""))
            failed_rank = int(
                event.get("failed_rank", event.get("payload", {}).get("failed_rank", event.get("rank")))
            )
            if transition_id and transition_id in applied_transition_ids:
                return failed_rank
            transition = event.get("transition") or "drop_unit"
            report_boundary_phase(
                control,
                framework="fluidft",
                rank=rank,
                phase=BoundaryPhase.RECOVERING,
                boundary_id=boundary_id,
                step=step,
            )
            emit_control_event(
                control,
                "transition_applying",
                rank=rank,
                framework="fluidft",
                transition=transition,
                transition_id=transition_id,
                failed_rank=failed_rank,
            )
            if failed_rank in set(backend.active_ranks):
                session.report_loss(rank=failed_rank)
            if transition_id:
                applied_transition_ids.add(transition_id)
            if fluid_model.refresh() and rank in set(backend.active_ranks):
                emit_control_event(
                    control,
                    "transition_applied",
                    rank=rank,
                    framework="fluidft",
                    transition=transition,
                    transition_id=transition_id,
                    pre_membership_epoch=event.get("pre_membership_epoch"),
                    post_membership_epoch=event.get("post_membership_epoch"),
                    failed_rank=failed_rank,
                    active_ranks=list(backend.active_ranks),
                )
            return failed_rank

        def propose_recovery_if_needed(event: dict, *, boundary_id: str, step: int) -> dict | None:
            if event.get("kind") == "transition_committed":
                return event
            if event.get("kind") != "recovery_requested":
                return None
            failed_rank = int(event.get("failed_rank", event.get("rank")))
            survivor_ranks = [r for r in backend.active_ranks if r != failed_rank]
            proposer_rank = min(survivor_ranks) if survivor_ranks else rank
            if rank == proposer_rank:
                plan_started = time.perf_counter()
                decision = plan_loss_for_device_id(
                    session.state,
                    failed_rank,
                    planner=session.planner,
                )
                planning_elapsed_ms = (time.perf_counter() - plan_started) * 1000.0
                transition = _snake_transition_name(decision.transition_name)
                emit_control_event(
                    control,
                    "recovery_planned",
                    rank=rank,
                    framework="fluidft",
                    failed_rank=failed_rank,
                    transition=transition,
                    plan=decision.as_record(),
                    planning_elapsed_ms=planning_elapsed_ms,
                    boundary_id=boundary_id,
                    step=step,
                )
                control.recovery_proposal(
                    RecoveryProposal(
                        failed_rank=failed_rank,
                        failure_id=event.get("failure_id"),
                        transition=transition,
                        pre_membership_epoch=int(event.get("pre_membership_epoch", 0)),
                        survivor_ranks=tuple(survivor_ranks),
                        proposer_rank=rank,
                        plan=decision.as_record(),
                        runtime_steps=(
                            "quiesce",
                            "rebuild_process_groups",
                            "redistribute_state",
                            "resume",
                        ),
                    ),
                    rank=rank,
                )
            return recovery_watcher.wait(exception_transition_wait_s)

        def handle_recovery_event(event: dict | None, *, boundary_id: str, step: int) -> int | None:
            committed = propose_recovery_if_needed(event or {}, boundary_id=boundary_id, step=step)
            if committed is None:
                return None
            if committed.get("kind") != "transition_committed":
                return None
            return apply_committed_transition(committed, boundary_id=boundary_id, step=step)

        for step in range(args.steps):
            if not fluid_model.refresh():
                rank0_print(rank, f"fluidft rank {rank} parked after DropUnit")
                break

            applied_transition: tuple[str, int] | None = None
            boundary_id = f"step-{step}"
            active_ranks = list(backend.active_ranks)
            active_world = max(1, len(active_ranks))
            data_rank = _active_data_rank(rank, active_ranks)
            report_boundary_phase(
                control,
                framework="fluidft",
                rank=rank,
                phase=BoundaryPhase.READY,
                boundary_id=boundary_id,
                step=step,
            )
            event = recovery_watcher.pop()
            if event is None and boundary_sync_poll_s > 0:
                event = recovery_watcher.wait(boundary_sync_poll_s)
            failed_rank = handle_recovery_event(event, boundary_id=boundary_id, step=step)
            if failed_rank is not None:
                applied_transition = ("drop_unit", failed_rank)
                if not fluid_model.refresh():
                    rank0_print(rank, f"fluidft rank {rank} parked after DropUnit")
                    break
                active_ranks = list(backend.active_ranks)
                active_world = max(1, len(active_ranks))
                data_rank = _active_data_rank(rank, active_ranks)

            with session.boundary("step"):
                batch = make_batch(
                    data,
                    rank=data_rank,
                    world=active_world,
                    step=step,
                    batch_per_rank=args.batch_per_rank,
                    device=device,
                )
                optimizer.zero_grad(set_to_none=True)
                current_phase = BoundaryPhase.FORWARD
                report_boundary_phase(
                    control,
                    framework="fluidft",
                    rank=rank,
                    phase=current_phase,
                    boundary_id=boundary_id,
                    step=step,
                )
                try:
                    loss = fluid_model(**batch).loss
                    current_phase = BoundaryPhase.BACKWARD
                    report_boundary_phase(
                        control,
                        framework="fluidft",
                        rank=rank,
                        phase=current_phase,
                        boundary_id=boundary_id,
                        step=step,
                    )
                    loss.backward()
                except Exception as exc:
                    report_boundary_phase(
                        control,
                        framework="fluidft",
                        rank=rank,
                        phase=BoundaryPhase.RECOVERING,
                        boundary_id=boundary_id,
                        step=step,
                    )
                    report_recovery_event(
                        control,
                        RecoveryEvent(
                            kind="pytorch_ddp_exception",
                            phase=current_phase,
                            boundary_id=boundary_id,
                            payload={
                                "rank": rank,
                                "exception": type(exc).__name__,
                                "message": str(exc),
                                "step": step,
                            },
                        ),
                        rank=rank,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    event = recovery_watcher.wait(exception_transition_wait_s)
                    failed_rank = handle_recovery_event(
                        event,
                        boundary_id=boundary_id,
                        step=step,
                    )
                    if failed_rank is None:
                        raise
                    applied_transition = ("drop_unit", failed_rank)
                    if not fluid_model.refresh():
                        rank0_print(rank, f"fluidft rank {rank} parked after DropUnit")
                        break

                report_boundary_phase(
                    control,
                    framework="fluidft",
                    rank=rank,
                    phase=BoundaryPhase.OPTIMIZER_STEP,
                    boundary_id=boundary_id,
                    step=step,
                )
                try:
                    optimizer.step()
                except Exception as exc:
                    report_recovery_event(
                        control,
                        RecoveryEvent(
                            kind="optimizer_step_exception",
                            phase=BoundaryPhase.OPTIMIZER_STEP,
                            boundary_id=boundary_id,
                            safe_to_replay=False,
                            payload={
                                "rank": rank,
                                "exception": type(exc).__name__,
                                "message": str(exc),
                                "step": step,
                            },
                        ),
                        rank=rank,
                    )
                    raise
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                report_boundary_phase(
                    control,
                    framework="fluidft",
                    rank=rank,
                    phase=BoundaryPhase.COMMITTED,
                    boundary_id=boundary_id,
                    step=step,
                )
                if rank == 0:
                    report_step(
                        control,
                        framework="fluidft",
                        rank=rank,
                        world=active_world,
                        step=step,
                        loss=loss,
                    )
                    rank0_print(
                        rank,
                        f"fluidft step={step} loss={float(loss.detach().cpu()):.4f}",
                    )
                elif data_rank == 0:
                    emit_control_event(
                        control,
                        "metric_step",
                        rank=rank,
                        framework="fluidft",
                        world=active_world,
                        step=step,
                        loss=float(loss.detach().cpu()),
                    )
                    print(
                        f"fluidft survivor_rank={rank} step={step} "
                        f"loss={float(loss.detach().cpu()):.4f}",
                        flush=True,
                    )

                if rank in set(backend.active_ranks):
                    maybe_report_eval(
                        control,
                        framework="fluidft",
                        rank=rank,
                        world=active_world,
                        step=step,
                        model=fluid_model,
                        eval_tensors=eval_data,
                        batch_per_rank=args.batch_per_rank,
                        device=device,
                        eval_every=args.eval_every,
                        process_group=backend.active_pg,
                    )

                event = recovery_watcher.pop()
                failed_rank = handle_recovery_event(
                    event,
                    boundary_id=boundary_id,
                    step=step,
                )
                if failed_rank is not None:
                    applied_transition = ("drop_unit", failed_rank)

            if applied_transition is not None and rank in set(backend.active_ranks):
                transition, failed_rank = applied_transition
                emit_control_event(
                    control,
                    "transition_applied",
                    rank=rank,
                    framework="fluidft",
                    transition=transition,
                    failed_rank=failed_rank,
                    active_ranks=list(backend.active_ranks),
                )

        emit_control_event(
            control,
            "trainer_complete",
            rank=rank,
            framework="fluidft",
            elapsed=time.time() - started,
        )
        rank0_print(rank, f"FluidFT done in {time.time() - started:.1f}s")
    finally:
        try:
            recovery_watcher.stop()
        except UnboundLocalError:
            pass
        shutdown_dist()


if __name__ == "__main__":
    main()
