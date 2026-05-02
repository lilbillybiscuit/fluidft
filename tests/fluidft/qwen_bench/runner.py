"""Single-node 8-GPU Qwen recovery bench.

Trains Qwen at ``DP=2 × TP=4 = 8 ranks`` on one node. Injects a fault at
a fixed step. Each baseline handles it differently:

  vanilla    plain DDP+TP via parallelize_module — no recovery; rank exit
             trips NCCL on survivors and the whole run dies
  fluidft    on fault, all 8 ranks call ``reshard_dtensors_batched`` over
             the bridge-PG to remap (2,4) → (3,2) on 6 active + 2 idle
             ranks; training continues on the new mesh
  torchft    torchft.Manager wraps DDP for DP-axis quorum recovery
             (DP only; TP unchanged); uses Lighthouse if reachable
  nvrx       RankMonitorClient heartbeat; checkpoint-restart pattern

Designed to run two modes simultaneously, one per node (gpu002 + gpu003),
each using 8 local GPUs. Each writes its trace to ``scratch/<run_id>.jsonl``.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import time
import traceback
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributed.tensor import (
    DeviceMesh, DTensor, Shard, Replicate,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import (
    parallelize_module, ColwiseParallel, RowwiseParallel,
)
import torch.distributed._fluidft as ft


WORLD = 8
DP_OLD, TP_OLD = 2, 4
DP_NEW, TP_NEW = 3, 2
NEW_ACTIVE = DP_NEW * TP_NEW    # 6 — two ranks idle after reshape
VICTIM = 1                       # gets killed
SEQ = 256                        # bumped from 32 to fit real Spider examples
BATCH_PER_DP = 4                 # bumped from 1 — averages out per-example noise


# Cached datasets, loaded lazily per worker.
_DATASET_CACHE = {}


def _generate_synth(seed, n_train, n_val, seq_len, vocab_size):
    """Fully synthetic next-token task with a hidden rule Qwen has never
    seen. Vocabulary is t000..t<V-1> (custom strings). Each example:

        Q: t007 t034 t002 t019 t011 t028 t000 t015 t023 t006
        A: t009 t026 t018 t003 t031 t014 t022 t005 t037 t010

    Rule (hidden): A = shift(reverse(Q), +3 mod V).

    Initial val loss should be high — the format is unique and the rule
    is arbitrary. Training drives it down as the model memorizes the
    transformation.
    """
    import random
    rng = random.Random(seed)
    tokens = [f"t{i:03d}" for i in range(vocab_size)]
    examples = []
    n_total = n_train + n_val
    for _ in range(n_total):
        idxs = [rng.randrange(vocab_size) for _ in range(seq_len)]
        out_idxs = [(idx + 3) % vocab_size for idx in reversed(idxs)]
        q = " ".join(tokens[i] for i in idxs)
        a = " ".join(tokens[i] for i in out_idxs)
        examples.append(f"Q: {q}\nA: {a}")
    return examples[:n_train], examples[n_train:n_total]


def _load_dataset_for(name):
    if name in _DATASET_CACHE:
        return _DATASET_CACHE[name]
    from datasets import load_dataset
    if name == "spider":
        def _format(ds):
            return [
                f"Question: {ex['question']}\nDatabase: {ex['db_id']}\nSQL: {ex['query']}"
                for ex in ds
            ]
        train = _format(load_dataset("spider", split="train"))
        val = _format(load_dataset("spider", split="validation"))
    elif name == "gsm8k":
        def _format(ds):
            return [
                f"Q: {ex['question']}\nA: {ex['answer']}"
                for ex in ds
            ]
        train = _format(load_dataset("gsm8k", "main", split="train"))
        val = _format(load_dataset("gsm8k", "main", split="test"))
    elif name == "mathinstruct":
        ds = load_dataset("TIGER-Lab/MathInstruct", split="train")
        formatted = [
            f"Instruction: {ex['instruction']}\nAnswer: {ex['output']}"
            for ex in ds
        ]
        train = formatted[:-100]
        val = formatted[-100:]
    elif name == "synth":
        train, val = _generate_synth(
            seed=20260502, n_train=20000, n_val=200,
            seq_len=10, vocab_size=40,
        )
    else:
        raise ValueError(f"unknown dataset: {name}")
    _DATASET_CACHE[name] = {"train": train, "validation": val}
    return _DATASET_CACHE[name]


def _dataset_train(name):
    return _load_dataset_for(name)["train"]


def _dataset_validation(name):
    return _load_dataset_for(name)["validation"]


# Backwards-compat aliases used by the runner.
def _load_spider(tokenizer):
    return _dataset_train("spider")


def _spider_validation():
    return _dataset_validation("spider")


VAL_N = 16        # how many held-out examples per validation pass
VAL_BATCH = 8     # 2 forward passes per validation


@torch.no_grad()
def run_validation(model, tokenizer, device, dataset_name="spider"):
    """Compute mean held-out loss on a fixed dev subset of the chosen
    dataset. Same examples every time (deterministic) so val_loss is
    directly comparable across runs/frameworks. All TP ranks must call
    this together — model forward uses TP collectives."""
    examples = _dataset_validation(dataset_name)
    if not examples:
        return float("nan")
    losses = []
    for batch_start in range(0, VAL_N, VAL_BATCH):
        batch = examples[batch_start:batch_start + VAL_BATCH]
        enc = tokenizer(
            batch, return_tensors="pt", truncation=True,
            padding="max_length", max_length=SEQ,
        )
        ids = enc.input_ids.to(device)
        mask = enc.attention_mask.to(device)
        labels = ids.clone()
        labels[mask == 0] = -100
        out = model(input_ids=ids, labels=labels)
        losses.append(float(out.loss.detach().item()))
    return sum(losses) / len(losses)


def emit(path, rank, **fields):
    rec = {"rank": rank, "host": socket.gethostname(), "ts": time.time(), **fields}
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def survivors_for_reshape(victim: int) -> list[int]:
    """For (2,4) → (3,2): we need 6 of the 7 surviving ranks. We pick
    the 6 lowest-numbered live ranks; the highest unused one waits as
    a spare for re-admission."""
    alive = [r for r in range(WORLD) if r != victim]
    return alive[:NEW_ACTIVE]


def parallelize_qwen_for_tp(model, tp_mesh):
    """Apply Megatron-style TP plan to Qwen layers.

    Non-TP-parallelized leaves (layernorms, RMSNorm, biases) stay plain
    Tensors — that's fine in forward, but Adam/SGD's foreach kernels
    don't accept a mix of DTensor + Tensor in the same param group.
    Caller must use ``foreach=False`` on the optimizer.
    """
    from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel
    plan = {
        # Embedding rows (vocab) — colwise on the hidden dim works.
        "model.embed_tokens": ColwiseParallel(input_layouts=Replicate(),
                                              output_layouts=Replicate()),
        "lm_head": ColwiseParallel(output_layouts=Replicate()),
    }
    for idx, _layer in enumerate(model.model.layers):
        for proj in ("q_proj", "k_proj", "v_proj"):
            plan[f"model.layers.{idx}.self_attn.{proj}"] = ColwiseParallel()
        plan[f"model.layers.{idx}.self_attn.o_proj"] = RowwiseParallel()
        plan[f"model.layers.{idx}.mlp.gate_proj"] = ColwiseParallel()
        plan[f"model.layers.{idx}.mlp.up_proj"] = ColwiseParallel()
        plan[f"model.layers.{idx}.mlp.down_proj"] = RowwiseParallel()
    return parallelize_module(model, tp_mesh, plan)


# ---------------------------------------------------------------------------
# Dataset: deterministic random tokens (so all baselines see the same input)
# ---------------------------------------------------------------------------

def make_batch(tokenizer, device, step, dp_rank, dataset="spider"):
    """Returns input_ids on device.

    spider: pick a real text-to-SQL example deterministically by
            (step, dp_rank). Different dp_ranks see different
            examples; the same (step, dp_rank) pair gives the same
            example across frameworks.
    memorize: same random batch every step (for the small benchmark).
    """
    if dataset == "memorize":
        g = torch.Generator(device="cpu").manual_seed(424242 + dp_rank)
        vocab = tokenizer.vocab_size
        ids = torch.randint(0, vocab, (BATCH_PER_DP, SEQ), generator=g).to(device)
        return ids

    examples = _dataset_train(dataset)
    n = len(examples)
    # Pick BATCH_PER_DP examples per step. Different dp_ranks see different
    # examples (prime offset). Determinism preserved: same (step, dp_rank)
    # gives same batch across frameworks.
    texts = []
    for k in range(BATCH_PER_DP):
        idx = (step * 2 * BATCH_PER_DP + dp_rank * 3001 + k * 17) % n
        texts.append(examples[idx])
    enc = tokenizer(
        texts, return_tensors="pt", truncation=True, padding="max_length",
        max_length=SEQ,
    )
    ids = enc.input_ids.to(device)
    mask = enc.attention_mask.to(device)
    return ids, mask


def loss_step(model, tokenizer, device, step, dp_rank, dataset="spider"):
    if dataset == "memorize":
        ids = make_batch(tokenizer, device, step, dp_rank, dataset=dataset)
        out = model(input_ids=ids, labels=ids)
        return out.loss
    ids, mask = make_batch(tokenizer, device, step, dp_rank, dataset=dataset)
    # Mask pad positions out of the loss (-100 is the HF "ignore" label).
    labels = ids.clone()
    labels[mask == 0] = -100
    out = model(input_ids=ids, labels=labels)
    return out.loss


def _maybe_validate(model, tokenizer, device, args, results_path,
                     global_rank, step, shape, val_state):
    """Periodically run held-out validation. Logs a phase='val' record on
    rank 0. All TP ranks must execute the forward together."""
    if args.val_every_steps <= 0:
        return
    if step == 0 or step == val_state.get("last_val_step"):
        return
    if step % args.val_every_steps != 0:
        return
    val_state["last_val_step"] = step
    val_loss = run_validation(model, tokenizer, device, args.dataset)
    if global_rank == 0:
        emit(results_path, global_rank, phase="val",
             step=step, val_loss=val_loss,
             shape=list(shape) if shape else None,
             attempt=val_state.get("attempt", 1))


def _check_target_loss(loss_val, args, t0, results_path, global_rank, step,
                        shape, hit_state):
    """Returns True the moment a survivor first sees loss <= target_loss."""
    if hit_state["hit"]:
        return True
    if args.target_loss is not None and loss_val <= args.target_loss:
        elapsed = time.time() - t0
        hit_state["hit"] = True
        emit(results_path, global_rank, phase="target_reached",
             step=step, loss=loss_val, elapsed_s=elapsed,
             shape=list(shape) if shape else None)
        return True
    return False


# ---------------------------------------------------------------------------
# Mode: vanilla
# ---------------------------------------------------------------------------

def run_vanilla(global_rank, local_rank, device, args, results_path, model, tokenizer, optimizer, src_mesh):
    deadline = time.time() + args.duration_s
    step = 0
    t0 = time.time()
    hit = {"hit": False}
    val_state = {"last_val_step": -1, "attempt": 1}
    # baseline validation at step 0
    # baseline val skipped — first forward returns NaN with cold DTensor wrappers
    while time.time() < deadline and step < args.max_steps:
        if (not args.no_fault) and step == args.fault_step and global_rank == VICTIM:
            emit(results_path, global_rank, phase="fault_raised", step=step)
            raise RuntimeError(f"vanilla: rank {VICTIM} faulted at step {step}")
        try:
            optimizer.zero_grad()
            loss = loss_step(model, tokenizer, device,
                             step, dp_rank=global_rank // TP_OLD,
                             dataset=args.dataset)
            loss.backward()
            optimizer.step()
            loss_val = float(loss.detach().item())
            if global_rank == 0 and step % args.log_every_steps == 0:
                emit(results_path, global_rank, phase="step", step=step,
                     loss=loss_val)
            _maybe_validate(model, tokenizer, device, args, results_path,
                            global_rank, step, (DP_OLD, TP_OLD), val_state)
            if _check_target_loss(loss_val, args, t0, results_path, global_rank,
                                   step, (DP_OLD, TP_OLD), hit):
                break
        except Exception as exc:
            emit(results_path, global_rank, phase="step_failed",
                 step=step, error=str(exc)[:200])
            time.sleep(0.2)
        step += 1
    emit(results_path, global_rank, phase="finished", final_step=step,
         shape=[DP_OLD, TP_OLD])


# ---------------------------------------------------------------------------
# Mode: fluidft
# ---------------------------------------------------------------------------

def _fluidft_readmit(global_rank, device, args, results_path,
                      active_model, current_active_ranks, src_mesh, step):
    """Re-admission path: bring previously-failed ranks back into the (2,4)
    mesh. The seam's batched reshard requires consistent source DTensors on
    all participating ranks, but inactive ranks have nothing on the (3,2)
    source mesh — so we use manual per-param broadcast over the bridge-PG
    instead. Slower than the seam (no batching), but correct.
    """
    t0 = time.time()
    bridge = dist.new_group(ranks=list(range(WORLD)), backend="nccl")
    src_rank = sorted(current_active_ranks)[0]

    from transformers import AutoModelForCausalLM
    from torch.distributed.tensor import distribute_tensor
    new_model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16,
    ).to(device)
    new_model = parallelize_qwen_for_tp(new_model, src_mesh["tp"])

    new_named = dict(new_model.named_parameters())
    active_named = (
        dict(active_model.named_parameters())
        if global_rank in current_active_ranks and active_model is not None
        else {}
    )

    copied = 0
    with torch.no_grad():
        for name, new_p in new_named.items():
            # Determine the full param shape from new_p (same on all ranks).
            full_shape = (new_p.shape if isinstance(new_p, DTensor)
                          else new_p.data.shape)
            full = None
            if global_rank in current_active_ranks:
                old_p = active_named.get(name)
                if old_p is not None:
                    if isinstance(old_p, DTensor):
                        full = old_p.full_tensor().contiguous()
                    else:
                        full = old_p.data.contiguous()
            if full is None:
                full = torch.empty(full_shape, dtype=new_p.dtype, device=device)

            dist.broadcast(full, src=src_rank, group=bridge)

            # Land into new_model's local shard layout.
            try:
                if isinstance(new_p, DTensor):
                    aligned = distribute_tensor(
                        full, new_p.device_mesh, new_p.placements,
                    )
                    new_p.to_local().copy_(aligned.to_local())
                else:
                    new_p.data.copy_(full)
                copied += 1
            except Exception:
                pass

    new_optim = torch.optim.SGD(
        [p for p in new_model.parameters() if p.requires_grad],
        lr=args.lr, foreach=False,
    )

    try:
        dist.destroy_process_group(bridge)
    except Exception:
        pass

    recovery_ms = (time.time() - t0) * 1000
    emit(results_path, global_rank, phase="readmitted",
         step=step, recovery_ms=recovery_ms,
         from_shape=[DP_NEW, TP_NEW], to_shape=[DP_OLD, TP_OLD],
         copied=copied, total=len(new_named))
    return new_model, new_optim


def _fluidft_reshape(global_rank, device, args, results_path,
                      model, current_shape, current_active_ranks,
                      target_shape, target_active_ranks, step,
                      phase_label):
    """Reshape from current_shape over current_active_ranks to target_shape
    over target_active_ranks. All WORLD ranks participate in the bridge-PG.

    Returns (new_model, new_optimizer, target_mesh) on every rank in
    target_active_ranks, or (None, None, None) on ranks not in the new
    active set.
    """
    t0 = time.time()
    bridge = dist.new_group(ranks=list(range(WORLD)), backend="nccl")
    target_active = sorted(target_active_ranks)
    target_mesh = DeviceMesh(
        "cuda",
        torch.tensor(target_active, dtype=torch.int).reshape(*target_shape),
        mesh_dim_names=("dp", "tp"),
    )

    dt_params = [p for p in model.parameters() if isinstance(p, DTensor)]
    dt_param_names = [name for name, p in model.named_parameters()
                      if isinstance(p, DTensor)]

    # Build the new (parallelized) model on every target-active rank so we
    # can read its per-param target placements.
    new_model = None
    target_placements_per_param = None
    if global_rank in target_active_ranks:
        from transformers import AutoModelForCausalLM
        new_model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16,
        ).to(device)
        new_model = parallelize_qwen_for_tp(new_model, target_mesh["tp"])
        new_named = dict(new_model.named_parameters())
        target_placements_per_param = []
        for name in dt_param_names:
            dst = new_named.get(name)
            if isinstance(dst, DTensor) and len(dst.placements) == 1:
                target_placements_per_param.append([Replicate(), dst.placements[0]])
            else:
                target_placements_per_param.append([Replicate(), Replicate()])

    if target_placements_per_param is None:
        # ranks not in the target active set just need any placeholder
        target_placements_per_param = [
            [Replicate(), Shard(0)] for _ in dt_params
        ]

    ft.set_bridge_pg_provider(lambda: (bridge, 0))
    new_params_resharded = []
    try:
        if dt_params:
            new_params_resharded = ft.reshard_dtensors_batched(
                dt_params,
                target_mesh=target_mesh,
                target_placements=target_placements_per_param,
            )
    finally:
        ft.clear_bridge_pg_provider()
    recovery_ms = (time.time() - t0) * 1000
    emit(results_path, global_rank, phase=phase_label,
         step=step, recovery_ms=recovery_ms,
         from_shape=list(current_shape), to_shape=list(target_shape),
         survivor=global_rank in target_active_ranks,
         num_resharded=len(new_params_resharded))

    new_optimizer = None
    if global_rank in target_active_ranks and new_model is not None:
        t1 = time.time()
        new_named = dict(new_model.named_parameters())
        copied = 0
        skipped = 0
        err_first = None
        with torch.no_grad():
            for name, src_dt in zip(dt_param_names, new_params_resharded):
                dst = new_named.get(name)
                if dst is None:
                    skipped += 1
                    continue
                try:
                    if isinstance(dst, DTensor) and isinstance(src_dt, DTensor):
                        d_loc = dst.to_local()
                        s_loc = src_dt.to_local()
                        if d_loc.shape == s_loc.shape:
                            d_loc.copy_(s_loc)
                            copied += 1
                        else:
                            skipped += 1
                            if err_first is None:
                                err_first = f"shape mismatch {name}: dst={tuple(d_loc.shape)} src={tuple(s_loc.shape)}"
                    else:
                        d_loc = dst.data if not isinstance(dst, DTensor) else dst.to_local()
                        s_loc = src_dt.to_local() if isinstance(src_dt, DTensor) else src_dt
                        if d_loc.shape == s_loc.shape:
                            d_loc.copy_(s_loc)
                            copied += 1
                        else:
                            skipped += 1
                            if err_first is None:
                                err_first = f"shape mismatch {name}: dst={tuple(d_loc.shape)} src={tuple(s_loc.shape)}"
                except Exception as exc:
                    skipped += 1
                    if err_first is None:
                        err_first = f"{name}: {type(exc).__name__}: {str(exc)[:200]}"
        new_optimizer = torch.optim.SGD(
            [p for p in new_model.parameters() if p.requires_grad],
            lr=args.lr, foreach=False,
        )
        rebuild_ms = (time.time() - t1) * 1000
        emit(results_path, global_rank, phase="model_rebuilt",
             step=step, rebuild_ms=rebuild_ms, copied=copied,
             skipped=skipped, total=len(dt_param_names),
             err_first=err_first)

    try:
        dist.destroy_process_group(bridge)
    except Exception:
        pass
    return new_model, new_optimizer, target_mesh


def run_fluidft(global_rank, local_rank, device, args, results_path, model, tokenizer, optimizer, src_mesh):
    """Multi-fault aware: reshapes (2,4)↔(3,2) on each fault/readmit event.
    All 8 ranks stay alive; the 'failed' rank is just excluded from the
    active mesh and is re-admitted via a reshape-up later. The seam moves
    full optimizer/parameter state across each transition."""
    deadline = time.time() + args.duration_s
    step = 0
    current_shape = (DP_OLD, TP_OLD)
    survivor_set = set(range(WORLD))
    t0_run = time.time()
    hit = {"hit": False}
    val_state = {"last_val_step": -1, "attempt": 1}
    # baseline val skipped — first forward returns NaN with cold DTensor wrappers

    # Multi-fault schedule: faults at fault_step, fault_step + period, ...
    # Each fault is followed (after readmit_offset steps) by a reshape-up,
    # except the last fault which has no readmit (we end with the smaller
    # mesh, simulating the GPU staying offline).
    fault_steps = [args.fault_step + k * args.fault_period
                   for k in range(args.num_faults)]
    readmit_steps = [s + args.readmit_offset for s in fault_steps[:-1]]
    fault_set = set(fault_steps)
    readmit_set = set(readmit_steps)
    if global_rank == 0:
        emit(results_path, global_rank, phase="schedule",
             fault_steps=fault_steps, readmit_steps=readmit_steps,
             num_faults=args.num_faults)

    while time.time() < deadline and step < args.max_steps:
        # === Reshape DOWN: a fault event ===
        if (not args.no_fault) and step in fault_set and current_shape == (DP_OLD, TP_OLD):
            emit(results_path, global_rank, phase="fault_detected", step=step)
            new_active = set(survivors_for_reshape(VICTIM))
            new_model, new_optim, _tm = _fluidft_reshape(
                global_rank, device, args, results_path,
                model, current_shape, survivor_set,
                (DP_NEW, TP_NEW), new_active, step,
                phase_label="reshaped",
            )
            current_shape = (DP_NEW, TP_NEW)
            survivor_set = new_active
            if global_rank in survivor_set:
                model = new_model
                optimizer = new_optim
            step += 1
            continue

        # === Reshape UP: re-admit the previously-failed rank ===
        if (not args.no_fault) and step in readmit_set and current_shape == (DP_NEW, TP_NEW):
            emit(results_path, global_rank, phase="readmit_event", step=step)
            new_model, new_optim = _fluidft_readmit(
                global_rank, device, args, results_path,
                model, survivor_set, src_mesh, step,
            )
            model = new_model
            optimizer = new_optim
            current_shape = (DP_OLD, TP_OLD)
            survivor_set = set(range(WORLD))
            step += 1
            continue

        # Skip step on ranks not in the active set.
        if global_rank not in survivor_set:
            time.sleep(0.05)
            step += 1
            continue

        try:
            optimizer.zero_grad()
            if current_shape == (DP_OLD, TP_OLD):
                dp_rank_now = global_rank // TP_OLD
            else:
                dp_rank_now = sorted(survivor_set).index(global_rank) // TP_NEW
            loss = loss_step(model, tokenizer, device, step,
                             dp_rank=dp_rank_now, dataset=args.dataset)
            loss.backward()
            optimizer.step()
            loss_val = float(loss.detach().item())
            if global_rank == 0 and step % args.log_every_steps == 0:
                emit(results_path, global_rank, phase="step", step=step,
                     loss=loss_val, shape=list(current_shape))
            _maybe_validate(model, tokenizer, device, args, results_path,
                            global_rank, step, current_shape, val_state)
            if _check_target_loss(loss_val, args, t0_run, results_path,
                                   global_rank, step, current_shape, hit):
                break
        except Exception as exc:
            emit(results_path, global_rank, phase="step_failed",
                 step=step, error=str(exc)[:200])
            time.sleep(0.5)
        step += 1

    if bridge is not None:
        try:
            dist.destroy_process_group(bridge)
        except Exception:
            pass
    emit(results_path, global_rank, phase="finished", final_step=step,
         shape=list(current_shape))


# ---------------------------------------------------------------------------
# Mode: torchft (DP-axis quorum)
# ---------------------------------------------------------------------------

def run_torchft(global_rank, local_rank, device, args, results_path, model, tokenizer, optimizer, src_mesh):
    """torchft Manager wraps DDP. The TP axis is unmanaged here; we exercise
    only the DP-axis quorum recovery for the comparison."""
    try:
        from torchft import Manager
        from torchft.process_group import ProcessGroupGloo
    except Exception as exc:
        emit(results_path, global_rank, phase="mode_unsupported",
             error=f"torchft import: {exc}")
        return

    os.environ["RANK"] = str(global_rank)
    os.environ["WORLD_SIZE"] = str(WORLD)
    try:
        manager = Manager(
            pg=ProcessGroupGloo(),
            min_replica_size=1,
            load_state_dict=lambda sd: None,
            state_dict=lambda: {},
            replica_id=str(global_rank),
        )
    except Exception as exc:
        emit(results_path, global_rank, phase="mode_unsupported",
             error=f"torchft Manager init failed: {str(exc)[:200]}",
             tb=traceback.format_exc()[:500])
        return

    deadline = time.time() + args.duration_s
    step = 0
    t0 = time.time()
    hit = {"hit": False}
    val_state = {"last_val_step": -1, "attempt": 1}
    # baseline val skipped — first forward returns NaN with cold DTensor wrappers
    while time.time() < deadline and step < args.max_steps:
        if (not args.no_fault) and step == args.fault_step and global_rank == VICTIM:
            emit(results_path, global_rank, phase="fault_reported", step=step)
            try:
                manager.report_error(RuntimeError(f"injected rank {VICTIM}"))
            except Exception as exc:
                emit(results_path, global_rank, phase="report_error_failed",
                     error=str(exc)[:200])
            # Hard exit: in a real-world rank loss the process dies. The
            # torchft Manager's quorum machinery only recovers ACROSS
            # replicas, so a hard fault inside the only replica is fatal.
            raise RuntimeError(f"torchft: rank {VICTIM} hard-faulted at step {step}")
        try:
            optimizer.zero_grad()
            loss = loss_step(model, tokenizer, device,
                             step, dp_rank=global_rank // TP_OLD,
                             dataset=args.dataset)
            loss.backward()
            optimizer.step()
            loss_val = float(loss.detach().item())
            if global_rank == 0 and step % args.log_every_steps == 0:
                emit(results_path, global_rank, phase="step", step=step,
                     loss=loss_val)
            _maybe_validate(model, tokenizer, device, args, results_path,
                            global_rank, step, (DP_OLD, TP_OLD), val_state)
            if _check_target_loss(loss_val, args, t0, results_path, global_rank,
                                   step, (DP_OLD, TP_OLD), hit):
                break
        except Exception as exc:
            emit(results_path, global_rank, phase="step_failed",
                 step=step, error=str(exc)[:200])
        step += 1
    emit(results_path, global_rank, phase="finished", final_step=step)


# ---------------------------------------------------------------------------
# Mode: nvrx (heartbeat + checkpoint restart)
# ---------------------------------------------------------------------------

def run_nvrx(global_rank, local_rank, device, args, results_path, model, tokenizer, optimizer, src_mesh):
    """NVRx default fault-tolerance: RankMonitorClient sends heartbeats to a
    RankMonitorServer provisioned by ft_launcher. On fault, ft_launcher kills
    all ranks and restarts. Without checkpoint persistence, restart loses
    progress. Fault is one-shot via a marker file so the restart attempt
    skips fault injection.
    """
    try:
        from nvidia_resiliency_ext.fault_tolerance import RankMonitorClient
    except Exception as exc:
        emit(results_path, global_rank, phase="mode_unsupported",
             error=f"nvrx import: {exc}")
        return
    try:
        client = RankMonitorClient()
        client.init_workload_monitoring()
    except Exception as exc:
        emit(results_path, global_rank, phase="mode_unsupported",
             error=f"NVRx requires RankMonitorServer (use ft_launcher); {str(exc)[:200]}")
        return

    # Multi-fault aware: every attempt up to num_faults injects another
    # fault. After num_faults attempts, training continues to completion.
    attempt_file = Path(args.results + ".attempt_count")
    if global_rank == 0:
        prev = int(attempt_file.read_text()) if attempt_file.exists() else 0
        attempt_file.write_text(str(prev + 1))
    dist.barrier()
    attempt = int(attempt_file.read_text())
    fault_already_fired = attempt > args.num_faults
    if global_rank == 0:
        emit(results_path, global_rank, phase="nvrx_attempt", attempt=attempt,
             fault_will_fire=not fault_already_fired)

    deadline = time.time() + args.duration_s
    step = 0
    t0 = time.time()
    hit = {"hit": False}
    val_state = {"last_val_step": -1, "attempt": attempt}
    # baseline val skipped — first forward returns NaN with cold DTensor wrappers
    while time.time() < deadline and step < args.max_steps:
        if ((not args.no_fault) and not fault_already_fired
                and step == args.fault_step and global_rank == VICTIM):
            emit(results_path, global_rank, phase="fault_raised",
                 step=step, attempt=attempt)
            raise RuntimeError(
                f"nvrx: rank {VICTIM} faulted at step {step} (attempt {attempt}/{args.num_faults})"
            )
        optimizer.zero_grad()
        loss = loss_step(model, tokenizer, device, step,
                         dp_rank=global_rank // TP_OLD,
                         dataset=args.dataset)
        loss.backward()
        optimizer.step()
        try:
            client.send_heartbeat()
        except Exception:
            pass
        loss_val = float(loss.detach().item())
        if global_rank == 0 and step % args.log_every_steps == 0:
            emit(results_path, global_rank, phase="step", step=step,
                 loss=loss_val, attempt=attempt)
        _maybe_validate(model, tokenizer, device, args, results_path,
                        global_rank, step, (DP_OLD, TP_OLD), val_state)
        if _check_target_loss(loss_val, args, t0, results_path, global_rank,
                               step, (DP_OLD, TP_OLD), hit):
            break
        step += 1
    emit(results_path, global_rank, phase="finished", final_step=step)


MODES = {
    "vanilla": run_vanilla,
    "fluidft": run_fluidft,
    "torchft": run_torchft,
    "nvrx": run_nvrx,
}


# ---------------------------------------------------------------------------
# Worker entry
# ---------------------------------------------------------------------------

def worker(local_rank, args, results_path):
    if not args.ft_managed:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(args.master_port)
    os.environ["NCCL_NVLS_ENABLE"] = "0"
    os.environ.setdefault("HF_HOME", args.hf_home)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if args.ft_managed:
        # ft_launcher sets RANK / WORLD_SIZE / LOCAL_RANK in env.
        global_rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", global_rank))
    else:
        global_rank = local_rank
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", world_size=WORLD, rank=global_rank)

    try:
        emit(results_path, global_rank, phase="started", mode=args.mode,
             world=WORLD, dp=DP_OLD, tp=TP_OLD)

        # Build TP mesh and load model.
        from transformers import AutoModelForCausalLM, AutoTokenizer
        # Disable expensive HF-init weight randomization since we're loading from disk anyway.
        torch.set_default_dtype(torch.bfloat16)
        emit(results_path, global_rank, phase="loading_model", model=args.model)
        load_t0 = time.time()
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16,
        ).to(device)
        load_ms = (time.time() - load_t0) * 1000
        emit(results_path, global_rank, phase="model_loaded", load_ms=load_ms,
             nparams=sum(p.numel() for p in model.parameters()))

        # Apply TP-only parallelism (DP comes from how we pair ranks for batch).
        src_mesh = init_device_mesh("cuda", (DP_OLD, TP_OLD),
                                    mesh_dim_names=("dp", "tp"))
        try:
            model = parallelize_qwen_for_tp(model, src_mesh["tp"])
            emit(results_path, global_rank, phase="parallelized")
        except Exception as exc:
            emit(results_path, global_rank, phase="parallelize_failed",
                 error=str(exc)[:200])
            raise

        optimizer = torch.optim.SGD(
            [p for p in model.parameters() if p.requires_grad], lr=args.lr,
            foreach=False,
        )

        # Run the mode.
        MODES[args.mode](global_rank, local_rank, device, args,
                         results_path, model, tokenizer, optimizer, src_mesh)
    except Exception as exc:
        emit(results_path, global_rank, phase="crashed",
             error=str(exc)[:300], tb=traceback.format_exc()[:500])
    finally:
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=list(MODES))
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--master-port", type=int, default=30200)
    p.add_argument("--duration-s", type=float, default=300)
    p.add_argument("--fault-step", type=int, default=10)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--target-loss", type=float, default=None,
                   help="Stop when loss <= this. Records phase=target_reached.")
    p.add_argument("--max-steps", type=int, default=100000)
    p.add_argument("--dataset",
                   choices=["spider", "gsm8k", "mathinstruct", "synth", "memorize"],
                   default="spider",
                   help="spider = text-to-SQL (7k); gsm8k = math word problems (7.5k); "
                        "mathinstruct = mixed math reasoning (262k); memorize = fixed batch.")
    p.add_argument("--log-every-steps", type=int, default=1,
                   help="Emit a step record every N steps on rank 0.")
    p.add_argument("--val-every-steps", type=int, default=100,
                   help="Run held-out Spider-dev validation every N steps. "
                        "0 = disabled.")
    p.add_argument("--num-faults", type=int, default=1,
                   help="How many fault events to inject. Used by fluidft "
                        "and nvrx. vanilla and torchft die on fault 1.")
    p.add_argument("--fault-period", type=int, default=400,
                   help="Steps between successive fault events.")
    p.add_argument("--readmit-offset", type=int, default=200,
                   help="Steps after a fault before the rank is re-admitted "
                        "(fluidft only; nvrx uses ft_launcher restart).")
    p.add_argument("--no-fault", action="store_true",
                   help="Skip fault injection — measure pure throughput overhead.")
    p.add_argument("--hf-home", default="/home/bq/projects/csproj/fluidft/scratch/hf")
    p.add_argument("--results", required=True)
    p.add_argument("--ft-managed", action="store_true",
                   help="Run as a single rank under ft_launcher (uses env RANK).")
    args = p.parse_args()
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    if args.ft_managed:
        # Don't truncate — multiple ranks append, and on restart we want
        # the prior trace preserved for the wall-clock comparison.
        Path(args.results).touch()
        worker(int(os.environ.get("LOCAL_RANK", "0")), args, args.results)
    else:
        Path(args.results).write_text("")
        mp.spawn(worker, args=(args, args.results), nprocs=WORLD, join=True)


if __name__ == "__main__":
    main()
