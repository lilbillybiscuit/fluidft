"""Long DP training run on 8 x T4 with two fault injections, logged to TensorBoard.

This is the "demo run" for the thesis: a small decoder-only transformer trains
for 1000 steps under DP=8, suffers two simulated rank kills, recovers via
fluidft `DropUnit` each time, and we record full telemetry to TensorBoard so
the loss curve, throughput, GPU memory, and GPU utilisation can be inspected
across the transitions.

Sequence:
    step      0 .. 349   training on DP=8           (active devices 0..7)
    step    350           fault A: kill rank 5      (DropUnit -> DP=7)
    step    351 .. 699   training on DP=7
    step    700           fault B: kill rank 6      (DropUnit -> DP=6)
    step    701 .. 999   training on DP=6

What goes into TensorBoard (one event file per rank, plus a "summary" file
written by rank 0):

    scalars (rank-0 only):
        train/loss                    per step
        train/loss_smoothed           50-step EMA
        perf/step_ms                  wall clock per step
        perf/tokens_per_sec           (active_world * batch * seq) / step_time
        perf/active_world             current DP size
        recovery/wall_ms              one point per fault
        recovery/event_step           x-coordinate marker for each fault

    scalars (per rank, written by every surviving rank):
        gpu/mem_alloc_mib/rank_<R>
        gpu/mem_reserved_mib/rank_<R>
        gpu/util_pct/rank_<R>          pynvml SM utilisation
        gpu/mem_util_pct/rank_<R>      pynvml memory-controller utilisation

To view:
    tensorboard --logdir runs/long_run_tb --bind_all

Run:
    python examples/long_run_tb.py            # spawns 8 procs internally
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import socket
import sys
import time
import traceback
from collections import deque
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

import fluidft as flft
from fluidft.compute.axes import Replicated
from fluidft.observe.events import Loss
from fluidft.backend.torch.ops import GroupSpec, quiesce, rebuild_groups

log = logging.getLogger("long_run_tb")


# ---------------------------------------------------------------------------
# Hyperparams
# ---------------------------------------------------------------------------

WORLD_SIZE = 8
TOTAL_STEPS = 1000

# Fault schedule: (step, rank_to_kill). Overridden by CLI flags below.
FAULT_A = (350, 5)
FAULT_B = (700, 6)

VOCAB = 8192
SEQ = 256
BATCH_PER_RANK = 16
HIDDEN = 768
N_LAYER = 12
N_HEAD = 12
LR = 3e-4
WARMUP_STEPS = 50
SEED = 0xF1A1D


# ---------------------------------------------------------------------------
# Tiny GPT (decoder-only, causal, single block design copied to N layers)
# ---------------------------------------------------------------------------


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_head, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class Block(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab=VOCAB, seq=SEQ, d_model=HIDDEN, n_layer=N_LAYER, n_head=N_HEAD):
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(seq, d_model)
        self.blocks = nn.ModuleList(Block(d_model, n_head) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)
        self.head.weight = self.tok.weight  # tied
        # GPT-2-style init: small embeddings so initial logits are O(1) and the
        # initial loss starts near ln(vocab) instead of blowing up.
        nn.init.normal_(self.tok.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos.weight, mean=0.0, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0).expand(B, T)
        x = self.tok(idx) + self.pos(pos)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        return self.head(x)


def _make_batch(rank: int, step: int, device: str = "cuda"):
    """Per-rank deterministic synthetic batch (same generator across the run on
    each rank, but different per rank/step so the loss decreases meaningfully).

    We synthesize a "copy with bigram bias" task: input is random tokens, target
    is shifted-by-one with a structured bias toward `(input + 1) % vocab` so the
    model can actually learn something."""
    g = torch.Generator(device=device).manual_seed(SEED + rank * 7919 + step)
    raw = torch.randint(0, VOCAB, (BATCH_PER_RANK, SEQ + 1), generator=g, device=device)
    inp = raw[:, :-1].clone()
    tgt_shifted = raw[:, 1:].clone()
    # 70 % of positions: target = (input + 1) mod V. 30 %: keep random target.
    mask = torch.rand(tgt_shifted.shape, generator=g, device=device) < 0.70
    tgt_shifted = torch.where(mask, (inp + 1) % VOCAB, tgt_shifted)
    return inp, tgt_shifted


# ---------------------------------------------------------------------------
# fluidft state
# ---------------------------------------------------------------------------


def _build_state(world: int) -> flft.TrainingState:
    devices = [
        flft.Device(id=i, type="cuda", mem=15 * 1024**3, flops=8.1e12, node_id=0)
        for i in range(world)
    ]
    typed = flft.init_typed_mesh(
        device_type="cuda",
        mesh_shape=(world,),
        mesh_dim_names=("dp",),
        mesh_dim_types=(Replicated(),),
        devices=devices,
    )
    tensors = [
        flft.TensorMeta(fqn=name, shape=tuple(p.shape), dtype="float32", role="parameter")
        for name, p in TinyGPT().named_parameters()
    ]
    layout = flft.Layout(mesh=typed, pi={})
    state = flft.TrainingState(
        devices=devices,
        mesh=typed,
        tensors=tensors,
        layout=layout,
        optimizer_state={t.fqn: flft.OptimizerStateMeta(fqn=t.fqn) for t in tensors},
    )
    return state


# ---------------------------------------------------------------------------
# Helpers: gradient averaging, LR schedule, GPU telemetry
# ---------------------------------------------------------------------------


def _allreduce_grads(model: nn.Module, group, world: int) -> None:
    for p in model.parameters():
        if p.grad is None:
            continue
        dist.all_reduce(p.grad.data, op=dist.ReduceOp.SUM, group=group)
        p.grad.data.div_(world)


def _lr_at(step: int, total: int = TOTAL_STEPS) -> float:
    if step < WARMUP_STEPS:
        return LR * (step + 1) / WARMUP_STEPS
    decay = 0.5 * (1.0 + math.cos(math.pi * (step - WARMUP_STEPS) / max(total - WARMUP_STEPS, 1)))
    return LR * (0.1 + 0.9 * decay)


class _NvmlProbe:
    """Best-effort pynvml wrapper. If pynvml is missing we just return zeros."""

    def __init__(self, device_index: int):
        self.handle = None
        try:
            import pynvml  # type: ignore
            pynvml.nvmlInit()
            self._nv = pynvml
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        except Exception as e:  # pragma: no cover - missing nvml is fine
            log.warning(f"pynvml unavailable: {e}")
            self._nv = None

    def sample(self) -> dict:
        if self.handle is None or self._nv is None:
            return {"util_pct": 0.0, "mem_util_pct": 0.0}
        try:
            u = self._nv.nvmlDeviceGetUtilizationRates(self.handle)
            return {"util_pct": float(u.gpu), "mem_util_pct": float(u.memory)}
        except Exception:
            return {"util_pct": 0.0, "mem_util_pct": 0.0}


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _do_drop_unit(
    *,
    rank: int,
    state: flft.TrainingState,
    active_pg,
    active_world: int,
    rank_to_drop: int,
    survivor_ranks_global: list[int],
) -> tuple[flft.TrainingState, object, int, bool, float, str]:
    """Plan + execute a DropUnit transition. Returns:
        (new_state, new_pg, new_world, is_dropped, recovery_seconds, transition_str)

    `survivor_ranks_global` is the list of *global* ranks that should remain in
    the new sub-PG, expressed as their identity in the *parent* PG (`active_pg`).
    Since we always use WORLD as parent here, they're the global rank ids.
    """
    t0 = time.perf_counter()
    failed_dev = None
    for d in state.mesh.devices:
        if d.id == rank_to_drop:
            failed_dev = d
            break
    assert failed_dev is not None, f"device {rank_to_drop} not in current mesh"

    planner = flft.Planner(policy=flft.Policy.default())
    plan = planner.plan(state, Loss(device=failed_dev))
    assert isinstance(plan, flft.DropUnit), \
        f"expected DropUnit, got {type(plan).__name__}"

    quiesce(group=active_pg)
    _, groups = rebuild_groups(
        [GroupSpec(name=f"dp_after_{rank_to_drop}", ranks=survivor_ranks_global,
                   backend="nccl", parent_pg=active_pg)],
        use_split=True,
    )

    if rank == rank_to_drop:
        return state, active_pg, active_world, True, time.perf_counter() - t0, str(plan)

    new_pg = groups[f"dp_after_{rank_to_drop}"]
    result = plan.apply(state)
    new_state = result.new_state
    new_world = len(survivor_ranks_global)
    return new_state, new_pg, new_world, False, time.perf_counter() - t0, str(plan)


def worker(rank: int, world: int, port: int, logdir: str,
           total_steps: int, fault_a: tuple[int, int], fault_b: tuple[int, int],
           results_q):  # noqa: PLR0915
    try:
        # Distributed init
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world)
        os.environ.setdefault("NCCL_NET_PLUGIN", "none")
        os.environ.setdefault("NCCL_DEBUG", "WARN")
        # Same trick as dp_only.py: we manage PG lifetime ourselves.
        os.environ.setdefault("TORCH_NCCL_ENABLE_MONITORING", "0")

        torch.cuda.set_device(rank)
        dist.init_process_group(
            backend="nccl",
            device_id=torch.device(f"cuda:{rank}"),
        )

        # Per-rank "I'm alive" line so the operator can see all 8 came up.
        gpu_name = torch.cuda.get_device_name(rank)
        free_b, total_b = torch.cuda.mem_get_info(rank)
        print(
            f"[init] rank {rank}/{world} on cuda:{rank} ({gpu_name}, "
            f"{free_b/1024**3:.1f}/{total_b/1024**3:.1f} GiB free); pid={os.getpid()}",
            flush=True,
        )

        # Identical seed -> identical initial weights across ranks
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        model = TinyGPT().to(f"cuda:{rank}")
        opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.01)
        if rank == 0:
            n_params = sum(p.numel() for p in model.parameters())
            print(
                f"[init] model: TinyGPT vocab={VOCAB} seq={SEQ} hidden={HIDDEN} "
                f"layers={N_LAYER} heads={N_HEAD} -> {n_params/1e6:.2f}M params",
                flush=True,
            )
            print(
                f"[init] schedule: {total_steps} steps, "
                f"fault A @ step {fault_a[0]} (kill rank {fault_a[1]}), "
                f"fault B @ step {fault_b[0]} (kill rank {fault_b[1]})",
                flush=True,
            )

        state = _build_state(world)
        active_pg = dist.group.WORLD
        active_world = world
        is_dropped = False
        survivors = list(range(world))

        # TensorBoard writers: rank 0 owns scalars + per-rank GPU stats from itself.
        # Other surviving ranks open their own writer in a sub-folder so per-rank
        # GPU telemetry is captured locally and shipped through the results queue
        # for rank 0 to merge (so we keep writers per-rank but to ONE logdir,
        # using distinct tag namespaces).
        from torch.utils.tensorboard import SummaryWriter
        Path(logdir).mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(Path(logdir) / f"rank_{rank}"))

        nvml = _NvmlProbe(rank)

        loss_ema = None
        ema_alpha = 0.05
        last_window = deque(maxlen=50)
        recovery_records: list[tuple[int, float, str]] = []  # (step, ms, label)

        # tqdm only on rank 0; other ranks print sparingly.
        pbar = None
        if rank == 0:
            from tqdm import tqdm
            pbar = tqdm(
                total=total_steps,
                desc=f"DP={active_world}",
                dynamic_ncols=True,
                mininterval=0.25,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]",
            )

        def _announce(msg: str) -> None:
            """Rank-0-only print that doesn't break the tqdm bar."""
            if rank != 0:
                return
            if pbar is not None:
                pbar.write(msg)
            else:
                print(msg, flush=True)

        for step in range(total_steps):
            if is_dropped:
                break

            # Inject fault A or B. Both branches are structurally identical.
            for label, (fstep, frank) in (("A", fault_a), ("B", fault_b)):
                if step != fstep:
                    continue
                _announce(
                    f"\n[fault {label}] step {step}: injecting Loss(rank={frank}); "
                    f"world {active_world} -> {active_world - 1}"
                )
                survivors = [r for r in survivors if r != frank]
                state, active_pg, active_world, is_dropped, rec_s, tstr = _do_drop_unit(
                    rank=rank, state=state, active_pg=active_pg, active_world=active_world,
                    rank_to_drop=frank, survivor_ranks_global=survivors,
                )
                if is_dropped:
                    print(f"[fault {label}] rank {rank}: dropped cleanly", flush=True)
                    break
                recovery_records.append((step, rec_s * 1000.0, tstr))
                writer.add_scalar("recovery/wall_ms", rec_s * 1000.0, step)
                writer.add_scalar("perf/active_world", active_world, step)
                writer.add_text("recovery/event", f"step {step}: {tstr}", step)
                _announce(
                    f"[fault {label}] step {step}: recovered via {tstr} in "
                    f"{rec_s*1000:.1f} ms; survivors={survivors}"
                )
                if pbar is not None:
                    pbar.set_description(f"DP={active_world}")
                break  # don't fall through to the training step on the fault step
            if step in (fault_a[0], fault_b[0]):
                if is_dropped:
                    break
                continue

            # Standard training step
            for g in opt.param_groups:
                g["lr"] = _lr_at(step, total_steps)

            x, y = _make_batch(rank, step)
            opt.zero_grad(set_to_none=True)

            t_step = time.perf_counter()
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, VOCAB), y.view(-1))
            loss.backward()
            _allreduce_grads(model, active_pg, active_world)
            opt.step()
            torch.cuda.synchronize()
            step_ms = (time.perf_counter() - t_step) * 1000.0

            loss_v = float(loss.detach().item())
            last_window.append(loss_v)
            loss_ema = loss_v if loss_ema is None else (1 - ema_alpha) * loss_ema + ema_alpha * loss_v

            # rank-0: top-line scalars
            if rank == 0:
                writer.add_scalar("train/loss", loss_v, step)
                writer.add_scalar("train/loss_smoothed", loss_ema, step)
                writer.add_scalar("train/lr", _lr_at(step, total_steps), step)
                writer.add_scalar("perf/step_ms", step_ms, step)
                tps = (active_world * BATCH_PER_RANK * SEQ) / max(step_ms / 1000.0, 1e-9)
                writer.add_scalar("perf/tokens_per_sec", tps, step)
                writer.add_scalar("perf/active_world", active_world, step)

            # per-rank GPU telemetry, sampled every 5 steps to keep file size sane
            if step % 5 == 0:
                mem_alloc = torch.cuda.memory_allocated(rank) / (1024**2)
                mem_reserved = torch.cuda.memory_reserved(rank) / (1024**2)
                nv = nvml.sample()
                writer.add_scalar(f"gpu/mem_alloc_mib/rank_{rank}", mem_alloc, step)
                writer.add_scalar(f"gpu/mem_reserved_mib/rank_{rank}", mem_reserved, step)
                writer.add_scalar(f"gpu/util_pct/rank_{rank}", nv["util_pct"], step)
                writer.add_scalar(f"gpu/mem_util_pct/rank_{rank}", nv["mem_util_pct"], step)

            # Live progress on rank 0 via tqdm postfix; periodic full line for log files.
            if pbar is not None:
                tps = (active_world * BATCH_PER_RANK * SEQ) / max(step_ms / 1000.0, 1e-9)
                pbar.set_postfix(
                    loss=f"{loss_v:.3f}",
                    ema=f"{loss_ema:.3f}",
                    ms=f"{step_ms:.1f}",
                    tok_s=f"{tps/1e3:.0f}k",
                    refresh=False,
                )
                pbar.update(1)
                if step % 100 == 0:
                    pbar.write(
                        f"  step {step:4d}/{total_steps}: loss={loss_v:.4f} "
                        f"ema={loss_ema:.4f} world={active_world} "
                        f"step_ms={step_ms:.1f} tok/s={tps/1e3:.0f}k"
                    )

        if pbar is not None:
            pbar.close()
        writer.flush()
        writer.close()

        if is_dropped:
            results_q.put({"rank": rank, "ok": True, "dropped": True})
            return

        # Final reduce of average loss-of-last-50 across survivors so we can
        # log a single bottom-line number per run.
        local_avg = sum(last_window) / max(len(last_window), 1)
        avg_t = torch.tensor([local_avg], device=f"cuda:{rank}")
        dist.all_reduce(avg_t, op=dist.ReduceOp.SUM, group=active_pg)
        avg_t.div_(active_world)
        results_q.put({
            "rank": rank,
            "ok": True,
            "dropped": False,
            "active_world_after": active_world,
            "final_avg_loss": float(avg_t.item()),
            "recovery_records": recovery_records,
        })

    except Exception as e:
        results_q.put({
            "rank": rank,
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "tb": traceback.format_exc(),
        })
    finally:
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _parse_fault(s: str) -> tuple[int, int]:
    step_s, rank_s = s.split(":")
    return int(step_s), int(rank_s)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logdir", default="runs/long_run_tb")
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS)
    parser.add_argument("--fault-a", type=_parse_fault, default=None,
                        help="STEP:RANK (default 350:5; pass 'none' to disable)")
    parser.add_argument("--fault-b", type=_parse_fault, default=None,
                        help="STEP:RANK (default 700:6)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    fa = args.fault_a if args.fault_a is not None else (min(FAULT_A[0], args.steps - 1), FAULT_A[1])
    fb = args.fault_b if args.fault_b is not None else (min(FAULT_B[0], args.steps - 1), FAULT_B[1])

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="[%(name)s/%(processName)s] %(message)s",
    )

    n_avail = torch.cuda.device_count()
    if n_avail < WORLD_SIZE:
        print(f"need {WORLD_SIZE} GPUs, have {n_avail}; aborting")
        sys.exit(1)

    # Fresh logdir per run
    logdir = Path(args.logdir) / time.strftime("%Y%m%d-%H%M%S")
    logdir.mkdir(parents=True, exist_ok=True)
    print(f"\nlogdir: {logdir}")
    print(f"open with: tensorboard --logdir {logdir} --bind_all\n")

    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(
            target=worker,
            args=(r, WORLD_SIZE, port, str(logdir), args.steps, fa, fb, q),
        )
        for r in range(WORLD_SIZE)
    ]
    t0 = time.perf_counter()
    for p in procs:
        p.start()
    deadline = time.time() + 1800  # 30 min
    for p in procs:
        p.join(timeout=max(0.1, deadline - time.time()))
    for p in procs:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
    wall = time.perf_counter() - t0

    results = []
    while not q.empty():
        results.append(q.get())
    results.sort(key=lambda r: r["rank"])

    print("\n========== fluidft long DP run on 8 x T4 ==========")
    print(f"wall-clock: {wall:.1f} s")

    fail = [r for r in results if not r["ok"]]
    if fail:
        for r in fail:
            print(f"rank {r['rank']}: ERROR -- {r['error']}")
            print(r["tb"])
        sys.exit(1)

    surviving = [r for r in results if not r.get("dropped")]
    dropped = [r for r in results if r.get("dropped")]
    print(f"survivors: {len(surviving)} / {WORLD_SIZE}, dropped: {[r['rank'] for r in dropped]}")
    for r in surviving:
        print(
            f"  rank {r['rank']:1d}: world_after={r['active_world_after']}, "
            f"avg_loss(last 50)={r['final_avg_loss']:.4f}, "
            f"recoveries={[(s, f'{ms:.1f}ms') for (s, ms, _) in r['recovery_records']]}"
        )

    rec_summary = {}
    for r in surviving:
        for (step, ms, tstr) in r["recovery_records"]:
            rec_summary.setdefault(step, []).append(ms)
    print("\nrecovery wall-clock (median across survivors):")
    for step, mss in sorted(rec_summary.items()):
        mss.sort()
        med = mss[len(mss) // 2]
        print(f"  fault @ step {step:4d}: median {med:.1f} ms (n={len(mss)})")

    # Save a JSON summary alongside the TB events
    out = {
        "wall_seconds": wall,
        "world_size": WORLD_SIZE,
        "total_steps": args.steps,
        "fault_a": list(fa),
        "fault_b": list(fb),
        "survivors": [r["rank"] for r in surviving],
        "dropped": [r["rank"] for r in dropped],
        "final_avg_loss_per_rank": {r["rank"]: r["final_avg_loss"] for r in surviving},
        "recovery_ms_per_step": {s: mss for s, mss in rec_summary.items()},
    }
    (Path(logdir) / "summary.json").write_text(json.dumps(out, indent=2))
    print(f"\nsummary: {logdir / 'summary.json'}")
    print("done.")


if __name__ == "__main__":
    main()
