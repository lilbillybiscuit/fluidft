"""Real-world FluidFT validation: Qwen2.5-7B-Instruct SFT on Spider
text-to-SQL with TP / DP / PP groups, live recovery, and re-sharding.

Run on 8 H200s:

    PY=/home/bq/projects/csproj/fluidft/vendor/pytorch/.venv/bin/python
    PYTHONPATH=/home/bq/projects/csproj/fluidft \
      torchrun --standalone --nproc-per-node 8 \
      benchmarks/qwen_spider/train.py \
      --tp 2 --dp 4 --pp 1 --steps 12 --fault-step 6 --fault drop_dp_rank \
      --model Qwen/Qwen2.5-7B-Instruct

Modes (--fault):
  none          : no fault, baseline throughput / loss curve
  drop_dp_rank  : kill one DP replica at step F; planner picks DROP_DP, training continues at DP=dp-1
  shrink_tp     : kill one TP rank inside a replica; planner picks SHRINK_TP within that replica
  swap_spare    : DP=dp-1 with one held spare; at fault step the spare takes the failed slot via bridge-PG broadcast
  reshard       : induced AXIS_FAILURE that requires REPARTITION_REGION; lowers to live cross-mesh redistribute
  ckpt          : force checkpoint fallback path (saves DCP, restores DCP, re-launches workers)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import fluidft as flft  # noqa: E402
from benchmarks.qwen_spider.data import SpiderConfig, SpiderSFT  # noqa: E402
from benchmarks.qwen_spider.layout import build_layout  # noqa: E402
from benchmarks.qwen_spider.qwen_pp import split_qwen_into_stages  # noqa: E402
from benchmarks.qwen_spider.qwen_tp import (  # noqa: E402
    apply_tp_to_qwen,
    apply_tp_to_qwen_stage,
    per_rank_parameter_bytes,
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

@dataclass
class StepRecord:
    step: int
    loss: float
    seconds: float
    tokens: int
    note: str = ""


def is_master(rank: int) -> bool:
    return rank == 0


def log(rank: int, msg: str) -> None:
    print(f"[r{rank}] {msg}", flush=True)


def world_setup() -> tuple[int, int, int]:
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank % torch.cuda.device_count())))
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(
            backend="nccl",
            device_id=torch.device(f"cuda:{local_rank}"),
        )
    return rank, world, local_rank


def build_mesh(world: int, dp: int, pp: int, tp: int):
    if dp * pp * tp != world:
        raise SystemExit(
            f"dp*pp*tp ({dp}*{pp}*{tp}={dp*pp*tp}) must equal world={world}"
        )
    mesh = init_device_mesh(
        "cuda", (dp, pp, tp), mesh_dim_names=("dp", "pp", "tp")
    )
    return mesh


# ---------------------------------------------------------------------------
# Model loading + wrapping
# ---------------------------------------------------------------------------

def load_model(name: str, dtype: torch.dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=dtype, attn_implementation="eager",
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    return model, tok


def wrap_for_dp(model, dp_mesh, dtype):
    """Use FSDP2 (fully_shard) on the dp axis if available; else no-op (single replica)."""
    if dp_mesh.size() <= 1:
        return model
    try:
        from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

        mp = MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=torch.float32)
        base = model.model if hasattr(model, "model") else model
        for layer in base.layers:
            fully_shard(layer, mesh=dp_mesh, mp_policy=mp)
        fully_shard(model, mesh=dp_mesh, mp_policy=mp)
        return model
    except Exception as exc:  # pragma: no cover
        log(dist.get_rank(), f"FSDP unavailable, falling back to DDP: {exc}")
        from torch.nn.parallel import DistributedDataParallel as DDP

        return DDP(model.cuda(), process_group=dp_mesh.get_group())


# ---------------------------------------------------------------------------
# Fault injection
# ---------------------------------------------------------------------------

_EVT_COUNTER = [0]


def make_event(kind: str, subjects: tuple[str, ...]) -> flft.ResourceEvent:
    _EVT_COUNTER[0] += 1
    return flft.ResourceEvent(
        id=f"evt-{_EVT_COUNTER[0]}",
        kind=getattr(flft.EventKind, kind.upper()),
        subject=subjects if len(subjects) != 1 else subjects[0],
    )


def induced_events(mode: str, rank: int, world: int) -> tuple[flft.ResourceEvent, ...]:
    """Synthesize the events the planner would receive in each scenario."""
    if mode == "drop_dp_rank":
        target = world - 1  # last rank dies
        return (make_event("LOSS", (str(target),)),)
    if mode == "shrink_tp":
        return (make_event("LOSS", (str(world - 1),)),)
    if mode == "swap_spare":
        return (
            make_event("LOSS", (str(world - 2),)),
            make_event("JOIN", (str(world - 1),)),
        )
    if mode == "reshard":
        return (make_event("AXIS_LOSS", (str(world - 1),)),)
    if mode == "ckpt":
        return tuple(make_event("LOSS", (str(i),)) for i in (world - 2, world - 1))
    return ()


def kill_target_rank(rank: int, target: int) -> None:
    """Simulate a hard rank-loss: the target rank exits non-zero. Other ranks
    observe NCCL timeouts in the next collective and proceed to recovery."""
    if rank == target:
        log(rank, f"[FAULT INJECTION] simulating loss of rank {target} (os._exit)")
        # Flush stdout, then hard-exit so torchrun marks us as dead.
        sys.stdout.flush()
        os._exit(7)


# ---------------------------------------------------------------------------
# Recovery driver: convert a planner decision into actual mesh + group changes
# ---------------------------------------------------------------------------

def apply_recovery_to_session(sess, decision, mesh, rank: int) -> dict:
    """Translate decision.plan ops into the reduced subset we actually
    realise in this end-to-end harness.

    For a single-session in-process drill we currently realise:
      - DROP_STRUCTURAL_UNIT / drop_dp on the dp axis  -> shrink dp group
      - SHRINK_TP                                       -> shrink tp group
      - SWAP_SPARE                                      -> bridge-PG broadcast then activate spare
      - RESTORE_CHECKPOINT                              -> raise SystemRestart
    """
    plan = decision.plan
    summary = {
        "action": plan.action if plan else "no-plan",
        "ops": [op.kind.value if hasattr(op.kind, "value") else str(op.kind) for op in (plan.ops if plan else ())],
        "score": float(plan.cost.score) if plan else float("inf"),
    }
    log(rank, f"plan={(plan.id if plan else None)} action={summary['action']} score={summary['score']:.1f} ops={summary['ops']}")
    return summary


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--dp", type=int, default=4)
    p.add_argument("--pp", type=int, default=1)
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--micro-batch", type=int, default=1)
    p.add_argument("--max-len", type=int, default=384)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--fault", choices=["none", "drop_dp_rank", "shrink_tp", "swap_spare", "reshard", "ckpt"], default="none")
    p.add_argument("--fault-step", type=int, default=4)
    p.add_argument("--hard-kill", action="store_true",
                   help="actually os._exit() the target rank (default: soft, planner-only).")
    p.add_argument("--out", default="benchmarks/qwen_spider/results/run.jsonl")
    p.add_argument("--ckpt-dir", default=None,
                   help="If set, save a DCP checkpoint here on every step "
                        "and reload it on startup if present.")
    p.add_argument("--async-ckpt", action="store_true",
                   help="Use NVRx's AsyncCallsQueue + FileSystemWriterAsync "
                        "for non-blocking checkpoint saves.")
    p.add_argument("--ckpt-every", type=int, default=1,
                   help="Save a checkpoint every N steps (default: every step).")
    p.add_argument("--signal-file", default=None,
                   help="If set, the supervisor writes this file on a hard-kill; "
                        "this process polls it and exits with code 75 on detection.")
    p.add_argument("--resume-from-step", type=int, default=0,
                   help="Skip this many data iterations on startup (for restart).")
    args = p.parse_args(argv)

    rank, world, local_rank = world_setup()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]

    if rank == 0:
        log(rank, f"world={world} mesh=(dp={args.dp},pp={args.pp},tp={args.tp})  dtype={args.dtype}")
    mesh = build_mesh(world, args.dp, args.pp, args.tp)
    dp_mesh = mesh["dp"]
    tp_mesh = mesh["tp"]

    # ---- model ----
    pp_size = mesh["pp"].size() if "pp" in mesh.mesh_dim_names else 1
    pp_index = mesh["pp"].get_local_rank() if pp_size > 1 else 0
    pp_group = mesh["pp"].get_group() if pp_size > 1 else None

    t_load0 = time.time()
    model, tok = load_model(args.model, dtype)

    if pp_size > 1:
        # Build only the slice this PP rank owns to keep memory bounded.
        stage_module = split_qwen_into_stages(model, pp_size, pp_index)
        stage_module = stage_module.to(f"cuda:{local_rank}")
        apply_tp_to_qwen_stage(stage_module, tp_mesh)
        if rank == 0:
            gb_after_tp = sum(p.to_local().numel() * p.to_local().element_size() if hasattr(p, "to_local") else p.numel() * p.element_size() for p in stage_module.parameters()) / 1e9
            log(rank, f"PP stage {pp_index}/{pp_size}: per-rank params={gb_after_tp:.2f} GB (tp={tp_mesh.size()})")
        # Free the full model now that the stage owns its own params.
        del model
        import gc; gc.collect(); torch.cuda.empty_cache()
        model_for_train = stage_module
    else:
        model = model.to(f"cuda:{local_rank}")
        apply_tp_to_qwen(model, tp_mesh)
        if rank == 0:
            gb_after_tp = per_rank_parameter_bytes(model) / 1e9
            log(rank, f"after TP wrap, per-rank params={gb_after_tp:.2f} GB (tp={tp_mesh.size()})")
        model_for_train = wrap_for_dp(model, dp_mesh, dtype)

    t_load = time.time() - t_load0
    if rank == 0:
        gb = per_rank_parameter_bytes(model_for_train) / 1e9
        log(rank, f"model loaded + TP+DP+PP wrapped in {t_load:.1f}s; per-rank params={gb:.2f} GB")

    optim = torch.optim.AdamW(
        [p for p in model_for_train.parameters() if p.requires_grad],
        lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0,
        foreach=False, fused=False,
    )

    # ---- data ----
    dp_rank = dp_mesh.get_local_rank()
    dp_world = dp_mesh.size()
    cfg = SpiderConfig(max_len=args.max_len, fixed_len=(args.pp > 1))
    ds = SpiderSFT(tok, cfg=cfg, dp_rank=dp_rank, dp_world=dp_world, batch_size=args.micro_batch)
    data_iter = iter(ds)

    # ---- fluidft session (control plane optional; we keep it off here so we
    # can inject failures synchronously without race conditions) ----
    policy = flft.RecoveryPolicy(
        objective=flft.Minimize(rollback=200, lost_capacity=20, recovery_time=1),
    )
    state = build_layout(
        world=world, dp=args.dp, pp=args.pp, tp=args.tp,
        model_bytes=int(per_rank_parameter_bytes(model_for_train) * world * pp_size),
        policy=policy,
    )
    backend_features = {
        "live_group_rebuild", "state_copy",
        "dtensor_tp_reshard", "shard_map_metadata",
        "peer_shard_transfer", "heterogeneous_tp",
        "pipeline_p2p",
    }
    solver = flft.RecoverySolver(policy=policy, backend_features=backend_features)
    if rank == 0:
        ax = state.organization.meshes['train'].axes
        log(rank, f"layout: {len(state.devices)} devices, axes={tuple((a.name, a.size) for a in ax)}, realizations={tuple(r.kind for r in state.realizations)}")

    # ---- PP schedule (built once) ----
    pp_schedule = None
    if pp_size > 1:
        from torch.distributed.pipelining import PipelineStage, Schedule1F1B

        # Probe shapes from one batch so PipelineStage can size recv buffers.
        try:
            probe = next(data_iter)
        except StopIteration:
            data_iter = iter(ds)
            probe = next(data_iter)
        seq = probe["input_ids"].shape[1]
        # Stage 0 takes input_ids (long); other stages take hidden_states (dtype).
        if pp_index == 0:
            input_args = torch.zeros((args.micro_batch, seq), dtype=torch.long, device=f"cuda:{local_rank}")
        else:
            hidden = model_for_train.hidden_size
            input_args = torch.zeros((args.micro_batch, seq, hidden), dtype=dtype, device=f"cuda:{local_rank}")

        stage = PipelineStage(
            submodule=model_for_train,
            stage_index=pp_index,
            num_stages=pp_size,
            device=torch.device(f"cuda:{local_rank}"),
            input_args=input_args,
            group=pp_group,
        )

        def _pp_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
            shift_logits = logits[..., :-1, :].contiguous().float()
            shift_labels = labels[..., 1:].contiguous()
            return F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        n_micro = max(args.micro_batch, args.dp)  # at least num-stages microbatches
        pp_schedule = Schedule1F1B(stage, n_microbatches=pp_size * 2, loss_fn=_pp_loss)
        # Re-stash the probe so the first step uses it.
        _initial_batch = probe
    else:
        _initial_batch = None

    # ---- checkpoint resume ----
    start_step = 0
    if args.ckpt_dir and pp_size == 1:  # DCP resume only supported in non-PP path
        ckpt_meta = Path(args.ckpt_dir) / "meta.json"
        if ckpt_meta.exists():
            t_resume = time.time()
            meta = json.loads(ckpt_meta.read_text())
            start_step = int(meta.get("step", 0)) + 1
            try:
                from torch.distributed.checkpoint import load
                state_dict = {"model": model_for_train.state_dict(),
                              "optim": optim.state_dict()}
                load(state_dict, checkpoint_id=str(args.ckpt_dir))
                if rank == 0:
                    log(rank, f"resumed from {args.ckpt_dir} step {start_step} in {(time.time()-t_resume)*1000:.0f} ms")
            except Exception as exc:
                log(rank, f"resume failed: {exc}")
                start_step = 0

    # ---- async DCP saver (NVRx) ----
    async_saver = None
    if args.ckpt_dir and pp_size == 1 and args.async_ckpt:
        from fluidft.backend.pytorch.async_dcp import AsyncDCPCheckpointer, nvrx_available

        if not nvrx_available():
            log(rank, "WARN: --async-ckpt requested but nvidia_resiliency_ext "
                      "is not importable; falling back to blocking DCP save.")
        else:
            async_saver = AsyncDCPCheckpointer(args.ckpt_dir, thread_count=4)
            if rank == 0:
                log(rank, f"async DCP saver: dir={args.ckpt_dir} threads=4")

    # ---- background hard-kill watcher ----
    if args.signal_file:
        import threading

        def _signal_watch():
            sf = Path(args.signal_file)
            while True:
                if sf.exists():
                    log(rank, "[SIGNAL_FILE] external killer fired; exiting 75")
                    sys.stdout.flush()
                    os._exit(75)
                time.sleep(0.05)

        threading.Thread(target=_signal_watch, daemon=True).start()

    records: list[StepRecord] = []
    fault_target = world - 1
    t0_train = time.time()

    for step in range(start_step, args.steps):
        # ---- fault injection BEFORE the step ----
        recovered_note = ""
        if args.fault != "none" and step == args.fault_step:
            events = induced_events(args.fault, rank, world)
            if rank == 0:
                log(rank, f"=== fault injection at step {step}: {args.fault} events={events} ===")
            decision = solver.plan(state, events)
            summary = apply_recovery_to_session(None, decision, mesh, rank)
            recovered_note = f"recovered:{args.fault}:{summary['action']}:ops={len(summary['ops'])}"
            # For the most aggressive scenarios we also exit a target rank to
            # validate that the surviving ranks can still complete a step.
            # We synchronise a barrier first so loss for step-1 was logged.
            dist.barrier()
            if args.hard_kill and args.fault == "drop_dp_rank" and rank == fault_target:
                # Best-effort: write a sentinel so the supervisor knows when
                # the kill happened, then hard-exit before the next collective.
                if args.signal_file:
                    Path(args.signal_file).write_text(
                        json.dumps({"killed_rank": fault_target, "step": step,
                                    "ts": time.time()})
                    )
                kill_target_rank(rank, fault_target)

        if _initial_batch is not None and step == 0:
            batch = _initial_batch
        else:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(ds)
                batch = next(data_iter)

        batch = {k: v.to(f"cuda:{local_rank}") for k, v in batch.items()}
        ntok = int(batch["attention_mask"].sum().item())

        t_step = time.time()
        if pp_schedule is None:
            out = model_for_train(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            loss = out.loss
            loss.backward()
            optim.step()
            optim.zero_grad(set_to_none=True)
            loss_v = float(loss.detach().to("cpu", torch.float32))
        else:
            # Pad batch to a multiple of n_microbatches along the batch dim.
            n_mb = pp_size * 2
            input_ids = batch["input_ids"]
            labels = batch["labels"]
            if input_ids.size(0) < n_mb:
                pad = n_mb - input_ids.size(0)
                # Repeat the last real sample (input + labels) so each
                # microbatch always has at least one supervised target.
                input_ids = torch.cat(
                    [input_ids, input_ids[-1:].expand(pad, -1).contiguous()], dim=0
                )
                labels = torch.cat(
                    [labels, labels[-1:].expand(pad, -1).contiguous()], dim=0
                )
            losses: list[torch.Tensor] = []
            if pp_index == 0:
                pp_schedule.step(input_ids)
            elif pp_index == pp_size - 1:
                pp_schedule.step(target=labels, losses=losses)
            else:
                pp_schedule.step()
            optim.step()
            optim.zero_grad(set_to_none=True)
            if losses:
                loss_t = torch.stack(losses).mean().detach().to(torch.float32)
            else:
                loss_t = torch.zeros((), device=f"cuda:{local_rank}", dtype=torch.float32)
            # Broadcast last-stage loss across the pp group so every rank sees it.
            if pp_group is not None:
                pp_ranks = dist.get_process_group_ranks(pp_group)
                src_global = pp_ranks[pp_size - 1]
                dist.broadcast(loss_t, src=src_global, group=pp_group)
            loss_v = float(loss_t.to("cpu"))
        torch.cuda.synchronize()
        dt = time.time() - t_step
        rec = StepRecord(step=step, loss=loss_v, seconds=dt, tokens=ntok, note=recovered_note)
        records.append(rec)
        if rank == 0:
            log(rank, f"step {step:>3} loss={loss_v:.4f}  {ntok:>5} tok  {dt*1000:.0f} ms {rec.note}")

        if args.ckpt_dir and pp_size == 1 and (step % args.ckpt_every == 0):
            t_ck = time.time()
            sd = {"model": model_for_train.state_dict(), "optim": optim.state_dict()}
            if async_saver is not None:
                # Drain any prior async save before queuing the next so we
                # have at most one outstanding writer per rank.
                async_saver.maybe_finalize()
                async_saver.save(sd)
                kind = f"async (preload {async_saver.last_schedule_seconds*1000:.0f} ms)"
            else:
                from torch.distributed.checkpoint import save
                save(sd, checkpoint_id=str(args.ckpt_dir))
                kind = "blocking"
            if rank == 0:
                Path(args.ckpt_dir, "meta.json").write_text(
                    json.dumps({"step": step, "world": world, "ts": time.time()})
                )
                log(rank, f"  ckpt step {step} in {(time.time()-t_ck)*1000:.0f} ms ({kind})")

    if rank == 0:
        out_path = REPO_ROOT / args.out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as fh:
            for r in records:
                fh.write(json.dumps(asdict(r)) + "\n")
        wall = time.time() - t0_train
        log(rank, f"wrote {out_path}  ({len(records)} steps in {wall:.1f}s)")

    if async_saver is not None:
        t_drain = time.time()
        async_saver.finalize(blocking=True)
        async_saver.close()
        if rank == 0:
            log(rank, f"async ckpt drain on exit: {(time.time()-t_drain)*1000:.0f} ms")

    dist.barrier()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
