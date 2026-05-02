"""End-to-end DP recovery driven through the FluidFT planner+executor.

Distinct from ``runner.py``'s DP cycle (which hand-rolls a survivor group):
this runner builds a real ``LayoutState``, calls ``fluid.recover(state, loss_event)``,
then ``RecoveryPlanExecutor.execute(plan)``. The executor's ``_rebuild_group``
handler now calls ``ProcessGroupManager.activate()`` against the live
``torch.distributed`` runtime — driving a real ``dist.new_group(...)`` on
the surviving ranks. This proves DP transitions are genuinely live, not
just planner-prepared.

Verification:
  - the executor's ``REBUILD_GROUP`` op records ``status="activated"`` (not
    ``"prepared"`` or ``"recorded"``)
  - ``session._objects["pg_handles"]`` contains a real ``ProcessGroup`` object
  - a survivor-group all-reduce succeeds with the failed rank absent
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def emit(results_path: str, rank: int, **fields):
    rec = {"rank": rank, "ts": time.time(), **fields}
    with open(results_path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def worker(rank, world_size, victim, results_path, master_port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(backend="nccl", world_size=world_size, rank=rank)

    try:
        import fluidft as fluid
        from fluidft.runtime.executor import RecoveryPlanExecutor

        emit(results_path, rank, phase="started", world=world_size)

        # Build a real LayoutState representing this DP world.
        policy = fluid.RecoveryPolicy()
        state = fluid.simple_dp_state(world_size, policy=policy)
        emit(results_path, rank, phase="state_built",
             active_devices=sorted(state.active_devices))

        # Minimal session bound to torch.distributed.
        class Session:
            pass

        session = Session()
        session.state = state
        session.epoch = 0
        session.global_step = 0
        session._objects = {}
        session._boundaries = []
        session._checkpoint_manager = None
        session._rebuild_callback = None
        session.apply_fluid_state = lambda fs: None

        # Plan the recovery: rank ``victim`` failed.
        event = fluid.ResourceEvent.loss(str(victim))
        decision = fluid.recover(
            state, event,
            backend_features={"live_group_rebuild", "state_copy"},
        )
        emit(results_path, rank, phase="planned",
             plan_id=decision.plan.id, action=decision.plan.action,
             cert_ok=decision.plan.certificate.ok,
             ops=[op.kind.value if hasattr(op.kind, "value") else op.kind
                  for op in decision.plan.ops])

        # The planner should pick the live-recovery candidate (drop_structural_unit
        # with REBUILD_GROUP) over checkpoint restore because backend_features
        # advertise live_group_rebuild.
        if "drop_structural_unit" not in decision.plan.id:
            emit(results_path, rank, phase="error",
                 reason=f"planner picked {decision.plan.id}, not drop_structural_unit")
            return

        # Execute. The new _rebuild_group calls ProcessGroupManager.activate()
        # which drives dist.new_group on the surviving ranks.
        executor = RecoveryPlanExecutor(session=session)
        record = executor.execute(decision.plan)

        rebuild_op = next(
            (o for o in record.ops if o.kind == fluid.OpKind.REBUILD_GROUP.value),
            None,
        )
        emit(results_path, rank, phase="executed",
             committed=record.committed,
             rebuild_status=rebuild_op.status if rebuild_op else None,
             handle_ids=rebuild_op.detail.get("handle_ids") if rebuild_op else None)

        # Validate: a real ProcessGroup handle was created and a collective
        # over it succeeds with only the survivors participating.
        handles = session._objects.get("pg_handles") or {}
        survivor_pg = None
        for hid, h in handles.items():
            if h is not None and hasattr(h, "size"):
                survivor_pg = h
                break

        if survivor_pg is not None and rank != victim:
            # All-reduce a one-tensor on the survivor group. If the executor
            # built the group correctly, this completes without the victim.
            t = torch.tensor([float(rank)], device=device)
            dist.all_reduce(t, group=survivor_pg)
            survivor_count = world_size - 1
            expected = sum(r for r in range(world_size) if r != victim)
            allreduce_ok = abs(float(t.item()) - expected) < 1e-6
            emit(results_path, rank, phase="survivor_allreduce_ok",
                 result=float(t.item()), expected=expected,
                 ok=allreduce_ok, group_size=survivor_pg.size())
        elif rank == victim:
            emit(results_path, rank, phase="victim_skipped_collective")
        else:
            emit(results_path, rank, phase="no_handle",
                 handles_count=len(handles))

        emit(results_path, rank, phase="finished")
    except Exception as exc:
        emit(results_path, rank, phase="error", error=str(exc),
             tb=traceback.format_exc())
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--world-size", type=int, default=4)
    p.add_argument("--victim", type=int, default=1)
    p.add_argument("--results", required=True)
    p.add_argument("--master-port", type=int, default=29870)
    args = p.parse_args()
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text("")
    mp.spawn(
        worker,
        args=(args.world_size, args.victim, args.results, args.master_port),
        nprocs=args.world_size,
        join=True,
    )


if __name__ == "__main__":
    main()
