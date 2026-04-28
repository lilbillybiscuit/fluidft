"""Real-library benchmark driver for TorchFT, NVRx, and fluidft."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
import traceback
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

import fluidft as flft
from fluidft.compute.axes import Replicated
from fluidft.baselines import FluidftPlanned
from fluidft.baselines.strategies import HandleResult, TrainingCtx

try:
    from examples.real_bench_common import (
        LR,
        RunCfg,
        SEED,
        UtilSampler,
        event_path,
        first_fault_step,
        free_port,
        load_jsonl,
        make_model,
        make_model_batch,
        model_param_bytes,
        status_path,
    )
except ModuleNotFoundError:
    from real_bench_common import (
        LR,
        RunCfg,
        SEED,
        UtilSampler,
        event_path,
        first_fault_step,
        free_port,
        load_jsonl,
        make_model,
        make_model_batch,
        model_param_bytes,
        status_path,
    )

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = Path("/tmp/fluidft_real_library_bench")
SUPPORTED_SCENARIOS = {
    "nvrx_ckpt_restart": {"no_fault", "dp_loss"},
    "torchft_drop": {"no_fault", "dp_loss"},
    "fluidft_planned": {"no_fault", "dp_loss", "tp_loss", "multi_fault"},
}


def _build_state(world: int, model: nn.Module):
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
    tensors = []
    for fqn, p in model.named_parameters():
        tensors.append(
            flft.TensorMeta(
                fqn=fqn,
                shape=tuple(p.shape),
                dtype=str(p.dtype).replace("torch.", ""),
                role="parameter",
            )
        )
    layout = flft.Layout(mesh=typed, pi={})
    return flft.TrainingState(
        devices=devices,
        mesh=typed,
        tensors=tensors,
        layout=layout,
        optimizer_state={t.fqn: flft.OptimizerStateMeta(fqn=t.fqn) for t in tensors},
    )


def _allreduce_grads(model, group, world):
    if group is None or world <= 1:
        return
    for p in model.parameters():
        if p.grad is None:
            continue
        dist.all_reduce(p.grad.data, op=dist.ReduceOp.SUM, group=group)
        p.grad.data.div_(world)


def _fluidft_worker(rank: int, port: int, cfg_dict: dict, q):
    cfg = RunCfg(**cfg_dict)
    util_sampler = None
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(cfg.world_size)
        os.environ.setdefault("NCCL_NET_PLUGIN", "none")
        os.environ.setdefault("NCCL_DEBUG", "WARN")
        os.environ.setdefault("TORCH_NCCL_ENABLE_MONITORING", "0")
        torch.cuda.set_device(rank)
        torch.cuda.reset_peak_memory_stats(rank)
        dist.init_process_group(
            backend="nccl",
            device_id=torch.device(f"cuda:{rank}"),
        )

        torch.manual_seed(SEED)
        device = torch.device(f"cuda:{rank}")
        model = make_model(cfg.model).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR)
        loss_fn = nn.MSELoss()
        param_bytes = model_param_bytes(model)

        def rebuild_optimizer(m):
            nonlocal opt
            opt = torch.optim.AdamW(m.parameters(), lr=LR)

        strategy = FluidftPlanned()
        state = _build_state(cfg.world_size, model)
        strategy.state = state
        strategy.session = flft.Session(state=state, policy=flft.Policy.default())

        ctx = TrainingCtx(
            rank=rank,
            world_size=cfg.world_size,
            active_pg=dist.group.WORLD,
            active_world=cfg.world_size,
        )

        if cfg.sample_util and rank == 0:
            util_sampler = UtilSampler(period_s=0.1)
            util_sampler.start()

        kill1 = cfg.n_warmup + cfg.n_before
        kill2 = kill1 + cfg.second_kill_offset if cfg.scenario == "multi_fault" else None
        n_total = cfg.n_warmup + cfg.n_before + cfg.n_after
        if kill2 is not None:
            n_total = max(n_total, kill2 + cfg.n_after)

        per_step_s: list[float] = []
        losses: list[tuple[int, float]] = []
        recoveries: list[dict[str, Any]] = []
        peak_mem_pre_fault = 0
        steps_completed = 0
        dropped_ranks: set[int] = set()

        for step in range(n_total):
            if ctx.is_dropped:
                break
            ctx.extra["step"] = step
            ctx.extra["dropped_ranks"] = set(dropped_ranks)

            inject = (
                (cfg.scenario in {"dp_loss", "multi_fault"} and step == kill1)
                or (cfg.scenario == "multi_fault" and step == kill2)
            )
            if inject:
                victim = cfg.rank_to_drop if step == kill1 else cfg.second_rank_to_drop
                dropped_ranks.add(victim)
                ctx.extra["dropped_ranks"] = set(dropped_ranks)
                if rank == 0:
                    peak_mem_pre_fault = max(
                        peak_mem_pre_fault,
                        torch.cuda.max_memory_allocated(rank),
                    )
                hr: HandleResult = strategy.handle_fault(
                    ctx,
                    victim,
                    model=model,
                    optimizer=opt,
                    rebuild_optimizer_fn=rebuild_optimizer,
                )
                ctx = hr.new_ctx
                recoveries.append(
                    {
                        "step": step,
                        "victim": victim,
                        "recovery_s": hr.recovery_s,
                        "steps_lost": hr.steps_lost,
                        "supported": hr.supported,
                        "quiesce_s": hr.quiesce_s,
                        "rebuild_pg_s": hr.rebuild_pg_s,
                        "redistribute_s": hr.redistribute_s,
                        "migrate_opt_s": hr.migrate_opt_s,
                        "ckpt_load_s": hr.ckpt_load_s,
                        "pg_reinit_s": hr.pg_reinit_s,
                    }
                )
                continue

            x, y = make_model_batch(model, rank, device, cfg.batch)
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            _allreduce_grads(model, ctx.active_pg, ctx.active_world)
            opt.step()
            torch.cuda.synchronize(rank)
            dt = time.perf_counter() - t0
            if step >= cfg.n_warmup:
                per_step_s.append(dt)
                losses.append((step, float(loss.detach().cpu().item())))
            steps_completed += 1

        peak_mem_total = torch.cuda.max_memory_allocated(rank)
        util_samples = util_sampler.stop() if util_sampler else []
        q.put(
            {
                "ok": True,
                "rank": rank,
                "strategy": cfg.strategy,
                "model": cfg.model,
                "scenario": cfg.scenario,
                "dropped": ctx.is_dropped,
                "param_bytes": param_bytes,
                "peak_mem_pre_fault": peak_mem_pre_fault,
                "peak_mem_total": peak_mem_total,
                "per_step_s": per_step_s,
                "losses": losses,
                "recoveries": recoveries,
                "active_world_after": ctx.active_world,
                "steps_completed": steps_completed,
                "util_samples": util_samples,
            }
        )
    except Exception as exc:
        if util_sampler is not None:
            try:
                util_sampler.stop()
            except Exception:
                pass
        q.put(
            {
                "ok": False,
                "rank": rank,
                "strategy": cfg_dict.get("strategy"),
                "model": cfg_dict.get("model"),
                "scenario": cfg_dict.get("scenario"),
                "error": f"{type(exc).__name__}: {exc}",
                "tb": traceback.format_exc(),
            }
        )
    finally:
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass


def _run_fluidft_local(cfg: RunCfg, timeout_s: int) -> dict:
    cfg_dict = asdict(cfg)
    port = free_port()
    mp_ctx = mp.get_context("spawn")
    q = mp_ctx.Queue()
    procs = [
        mp_ctx.Process(target=_fluidft_worker, args=(rank, port, cfg_dict, q))
        for rank in range(cfg.world_size)
    ]
    for proc in procs:
        proc.start()
    deadline = time.time() + timeout_s
    for proc in procs:
        proc.join(timeout=max(0.1, deadline - time.time()))
    for proc in procs:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
    results = []
    while not q.empty():
        results.append(q.get())
    results.sort(key=lambda row: row["rank"])
    return {"config": cfg_dict, "per_rank": results, "summary": _summarize(results, cfg_dict)}


def _make_work_dir(cfg: RunCfg) -> Path:
    work_dir = ARTIFACT_ROOT / f"{cfg.strategy}-{cfg.model}-{cfg.scenario}-{uuid.uuid4().hex[:8]}"
    work_dir.mkdir(parents=True, exist_ok=True)
    with (work_dir / "config.json").open("w") as fh:
        json.dump(asdict(cfg), fh)
    return work_dir


def _read_status(path: Path) -> Optional[dict[str, Any]]:
    try:
        with path.open() as fh:
            return json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _wait_for_rank_step(work_dir: Path, rank: int, target_step: int, timeout_s: int) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    rank_status = status_path(work_dir, rank)
    while time.time() < deadline:
        status = _read_status(rank_status)
        if status and status.get("current_step", -1) >= target_step:
            return status
        time.sleep(0.2)
    raise TimeoutError(f"rank {rank} never reached logical step {target_step}")


def _terminate(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def _normalize_util_samples(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    util_events = [event for event in events if event.get("event") == "util"]
    if not util_events:
        return []
    t0 = min(event["t"] for event in util_events)
    return [{"t_s": event["t"] - t0, "rows": event["rows"]} for event in util_events]


def _normalize_external_results(cfg: RunCfg, work_dir: Path, killed_at: Optional[float]) -> dict:
    results = []
    param_bytes = model_param_bytes(make_model(cfg.model))
    kill_step = first_fault_step(cfg)
    active_world_after = cfg.world_size
    if cfg.strategy == "torchft_drop" and cfg.scenario == "dp_loss":
        active_world_after = max(1, cfg.world_size - 1)

    for rank in range(cfg.world_size):
        events = load_jsonl(event_path(work_dir, rank))
        if not events:
            dropped = cfg.strategy == "torchft_drop" and cfg.scenario == "dp_loss" and rank == cfg.rank_to_drop
            results.append(
                {
                    "ok": dropped,
                    "rank": rank,
                    "strategy": cfg.strategy,
                    "model": cfg.model,
                    "scenario": cfg.scenario,
                    "dropped": dropped,
                    "param_bytes": param_bytes,
                    "peak_mem_pre_fault": 0,
                    "peak_mem_total": 0,
                    "per_step_s": [],
                    "losses": [],
                    "recoveries": [],
                    "active_world_after": active_world_after if dropped else 0,
                    "steps_completed": 0,
                    "util_samples": [],
                    **({} if dropped else {"error": "missing event log"}),
                }
            )
            continue

        steps = [event for event in events if event.get("event") == "step"]
        resumes = [event for event in events if event.get("event") == "resume"]
        finals = [event for event in events if event.get("event") == "final"]
        dropped = cfg.strategy == "torchft_drop" and cfg.scenario == "dp_loss" and rank == cfg.rank_to_drop and not finals
        final = finals[-1] if finals else {}

        recoveries = []
        if cfg.scenario == "dp_loss" and killed_at is not None and not dropped:
            first_post = next(
                (
                    event
                    for event in steps
                    if event.get("step", -1) >= kill_step and event.get("t", 0.0) >= killed_at
                ),
                None,
            )
            resume_after_fault = next(
                (event for event in resumes if event.get("t", 0.0) >= killed_at and event.get("step", 0) > 0),
                None,
            )
            steps_lost = 0
            if cfg.strategy == "nvrx_ckpt_restart" and resume_after_fault is not None:
                steps_lost = max(0, kill_step - int(resume_after_fault.get("checkpoint_step", 0)))
            recoveries.append(
                {
                    "step": kill_step,
                    "victim": cfg.rank_to_drop,
                    "recovery_s": (first_post["t"] - killed_at) if first_post else float("nan"),
                    "steps_lost": steps_lost,
                    "supported": True,
                    "quiesce_s": 0.0,
                    "rebuild_pg_s": 0.0,
                    "redistribute_s": 0.0,
                    "migrate_opt_s": 0.0,
                    "ckpt_load_s": 0.0,
                    "pg_reinit_s": 0.0,
                }
            )

        results.append(
            {
                "ok": bool(finals) or dropped,
                "rank": rank,
                "strategy": cfg.strategy,
                "model": cfg.model,
                "scenario": cfg.scenario,
                "dropped": dropped,
                "param_bytes": int(final.get("param_bytes", param_bytes)),
                "peak_mem_pre_fault": int(final.get("peak_mem_pre_fault", 0)),
                "peak_mem_total": int(final.get("peak_mem_total", 0)),
                "per_step_s": [event["dt_s"] for event in steps if event.get("step", -1) >= cfg.n_warmup],
                "losses": [
                    (int(event["step"]), float(event["loss"]))
                    for event in steps
                    if event.get("step", -1) >= cfg.n_warmup
                ],
                "recoveries": recoveries,
                "active_world_after": int(final.get("active_world_after", active_world_after)),
                "steps_completed": len(steps),
                "util_samples": _normalize_util_samples(events),
                **({} if finals or dropped else {"error": "missing final event"}),
            }
        )

    results.sort(key=lambda row: row["rank"])
    return {"config": asdict(cfg), "per_rank": results, "summary": _summarize(results, asdict(cfg))}


def _run_torchft_backend(cfg: RunCfg, timeout_s: int) -> dict:
    work_dir = _make_work_dir(cfg)
    cfg_path = work_dir / "config.json"
    lighthouse = shutil.which("torchft_lighthouse")
    if not lighthouse:
        raise RuntimeError("torchft_lighthouse is not available in PATH")

    bind_port = free_port()
    lighthouse_log = (work_dir / "lighthouse.log").open("w")
    lighthouse_proc = subprocess.Popen(
        [
            lighthouse,
            "--bind",
            f"127.0.0.1:{bind_port}",
            "--min_replicas",
            str(cfg.world_size if cfg.scenario == "no_fault" else max(1, cfg.world_size - 1)),
            "--quorum_tick_ms",
            "100",
            "--join_timeout_ms",
            "10000",
            "--heartbeat_timeout_ms",
            "5000",
        ],
        cwd=REPO_ROOT,
        stdout=lighthouse_log,
        stderr=subprocess.STDOUT,
    )
    time.sleep(1.0)
    if lighthouse_proc.poll() is not None:
        lighthouse_log.close()
        raise RuntimeError(f"torchft_lighthouse exited early; see {work_dir / 'lighthouse.log'}")

    procs: list[tuple[subprocess.Popen, Any]] = []
    killed_at = None
    try:
        for rank in range(cfg.world_size):
            env = os.environ.copy()
            env["TORCHFT_LIGHTHOUSE"] = f"http://127.0.0.1:{bind_port}"
            env["TORCHFT_TIMEOUT_SEC"] = "10"
            env["TORCHFT_QUORUM_TIMEOUT_SEC"] = "10"
            env["TORCHFT_CONNECT_TIMEOUT_SEC"] = "10"
            env["REPLICA_GROUP_ID"] = str(rank)
            env["NUM_REPLICA_GROUPS"] = str(cfg.world_size)
            env["CUDA_VISIBLE_DEVICES"] = str(rank)
            env["NCCL_HOSTID"] = str(rank)
            log_fh = (work_dir / f"torchft_rank_{rank}.log").open("w")
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--nnodes",
                    "1",
                    "--nproc_per_node",
                    "1",
                    f"--master_port={free_port()}",
                    "examples/torchft_real_backend.py",
                    "--config",
                    str(cfg_path),
                    "--work-dir",
                    str(work_dir),
                ],
                cwd=REPO_ROOT,
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
            procs.append((proc, log_fh))

        if cfg.scenario == "dp_loss":
            status = _wait_for_rank_step(work_dir, cfg.rank_to_drop, first_fault_step(cfg), timeout_s=timeout_s // 3)
            os.kill(int(status["pid"]), signal.SIGKILL)
            killed_at = time.time()

        deadline = time.time() + timeout_s
        for proc, _ in procs:
            remaining = max(0.1, deadline - time.time())
            proc.wait(timeout=remaining)
    finally:
        for proc, log_fh in procs:
            if proc.poll() is None:
                _terminate(proc)
            log_fh.close()
        _terminate(lighthouse_proc)
        lighthouse_log.close()

    return _normalize_external_results(cfg, work_dir, killed_at)


def _run_nvrx_backend(cfg: RunCfg, timeout_s: int) -> dict:
    work_dir = _make_work_dir(cfg)
    cfg_path = work_dir / "config.json"
    launcher = shutil.which("ft_launcher")
    if not launcher:
        raise RuntimeError("ft_launcher is not available in PATH")

    log_fh = (work_dir / "ft_launcher.log").open("w")
    proc = subprocess.Popen(
        [
            launcher,
            "--standalone",
            "--nnodes",
            "1",
            "--nproc-per-node",
            str(cfg.world_size),
            "--max-restarts",
            "3",
            "--monitor-interval",
            "1",
            "--ft-initial-rank-heartbeat-timeout",
            "10",
            "--ft-rank-heartbeat-timeout",
            "5",
            "examples/nvrx_real_backend.py",
            "--config",
            str(cfg_path),
            "--work-dir",
            str(work_dir),
        ],
        cwd=REPO_ROOT,
        env=os.environ.copy(),
        stdout=log_fh,
        stderr=subprocess.STDOUT,
    )

    killed_at = None
    try:
        if cfg.scenario == "dp_loss":
            status = _wait_for_rank_step(work_dir, cfg.rank_to_drop, first_fault_step(cfg), timeout_s=timeout_s // 3)
            os.kill(int(status["pid"]), signal.SIGKILL)
            killed_at = time.time()
        proc.wait(timeout=timeout_s)
    finally:
        if proc.poll() is None:
            _terminate(proc)
        log_fh.close()

    return _normalize_external_results(cfg, work_dir, killed_at)


def _unsupported_result(cfg: RunCfg) -> dict:
    results = [
        {
            "ok": False,
            "rank": rank,
            "strategy": cfg.strategy,
            "model": cfg.model,
            "scenario": cfg.scenario,
            "unsupported": True,
            "error": f"{cfg.strategy} does not support scenario {cfg.scenario}",
        }
        for rank in range(cfg.world_size)
    ]
    return {
        "config": asdict(cfg),
        "per_rank": results,
        "summary": {
            "survivors": 0,
            "ok": False,
            "unsupported": True,
            "error": f"{cfg.strategy} does not support scenario {cfg.scenario}",
        },
    }


def run_one_run(
    *,
    strategy: str,
    model: str,
    scenario: str,
    world_size: int = 8,
    n_before: int = 12,
    n_after: int = 12,
    n_warmup: int = 3,
    rank_to_drop: int = 3,
    second_rank_to_drop: int = 5,
    second_kill_offset: int = 8,
    batch: int = 32,
    timeout_s: int = 240,
    sample_util: bool = True,
) -> dict:
    cfg = RunCfg(
        strategy=strategy,
        model=model,
        scenario=scenario,
        world_size=world_size,
        n_before=n_before,
        n_after=n_after,
        n_warmup=n_warmup,
        rank_to_drop=rank_to_drop,
        second_rank_to_drop=second_rank_to_drop,
        second_kill_offset=second_kill_offset,
        batch=batch,
        sample_util=sample_util,
    )
    if scenario not in SUPPORTED_SCENARIOS.get(strategy, set()):
        return _unsupported_result(cfg)
    if strategy == "fluidft_planned":
        return _run_fluidft_local(cfg, timeout_s)
    if strategy == "torchft_drop":
        return _run_torchft_backend(cfg, timeout_s)
    if strategy == "nvrx_ckpt_restart":
        return _run_nvrx_backend(cfg, timeout_s)
    raise ValueError(f"unknown strategy: {strategy}")


def _summarize(results: list[dict], cfg: dict) -> dict:
    if results and all(row.get("unsupported") for row in results):
        return {
            "survivors": 0,
            "ok": False,
            "unsupported": True,
            "error": results[0].get("error"),
        }

    hard_errors = [row for row in results if not row.get("ok") and not row.get("dropped")]
    survivors = [row for row in results if row.get("ok") and not row.get("dropped")]
    if hard_errors:
        return {
            "survivors": len(survivors),
            "ok": False,
            "errors": [row.get("error") for row in hard_errors],
        }
    if not survivors:
        return {"survivors": 0, "ok": False}

    has_fault = cfg["scenario"] != "no_fault"
    all_step_s = [t for row in survivors for t in row.get("per_step_s", [])]
    median_step_s = statistics.median(all_step_s) if all_step_s else float("nan")
    throughput = (1.0 / median_step_s) if median_step_s > 0 else 0.0

    recovery_ms_med = float("nan")
    second_recovery_ms_med = float("nan")
    if has_fault:
        first_recs = [
            row["recoveries"][0]["recovery_s"] for row in survivors if row.get("recoveries")
        ]
        if first_recs:
            recovery_ms_med = statistics.median(first_recs) * 1000
        second_recs = [
            row["recoveries"][1]["recovery_s"]
            for row in survivors
            if len(row.get("recoveries", [])) >= 2
        ]
        if second_recs:
            second_recovery_ms_med = statistics.median(second_recs) * 1000

    stage_breakdown_ms = {}
    if has_fault:
        for stage in [
            "quiesce_s",
            "rebuild_pg_s",
            "redistribute_s",
            "migrate_opt_s",
            "ckpt_load_s",
            "pg_reinit_s",
        ]:
            vals = [
                row["recoveries"][0][stage]
                for row in survivors
                if row.get("recoveries")
            ]
            if vals:
                stage_breakdown_ms[stage[:-2] + "_ms"] = statistics.median(vals) * 1000

    pre_post = []
    if has_fault and survivors[0].get("recoveries"):
        kill_step = survivors[0]["recoveries"][0]["step"]
        for row in survivors:
            before = [val for step, val in row["losses"] if step < kill_step]
            after = [val for step, val in row["losses"] if step > kill_step]
            pre_post.append(
                {
                    "rank": row["rank"],
                    "last3_before_mean": statistics.mean(before[-3:]) if before else float("nan"),
                    "first3_after_mean": statistics.mean(after[:3]) if after else float("nan"),
                    "final_loss": after[-1] if after else float("nan"),
                }
            )

    peaks = [row["peak_mem_total"] for row in survivors]
    pre_peaks = [row["peak_mem_pre_fault"] for row in survivors if row["peak_mem_pre_fault"] > 0]
    return {
        "survivors": len(survivors),
        "ok": True,
        "recovery_ms_median": recovery_ms_med,
        "second_recovery_ms_median": second_recovery_ms_med,
        "stage_breakdown_ms": stage_breakdown_ms,
        "median_step_s": median_step_s,
        "throughput_steps_per_s": throughput,
        "peak_mem_mib_max": (max(peaks) / (1024**2)) if peaks else float("nan"),
        "peak_mem_mib_median": statistics.median(peaks) / (1024**2) if peaks else float("nan"),
        "peak_mem_mib_pre_fault_max": max(pre_peaks) / (1024**2) if pre_peaks else float("nan"),
        "active_world_after": survivors[0]["active_world_after"],
        "loss_continuity": pre_post,
        "param_bytes": survivors[0]["param_bytes"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--strategy",
        required=True,
        choices=["nvrx_ckpt_restart", "torchft_drop", "fluidft_planned"],
    )
    parser.add_argument("--model", required=True, choices=["tiny", "mid", "large"])
    parser.add_argument(
        "--scenario",
        required=True,
        choices=["no_fault", "dp_loss", "tp_loss", "multi_fault"],
    )
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--n-before", type=int, default=12)
    parser.add_argument("--n-after", type=int, default=12)
    parser.add_argument("--n-warmup", type=int, default=3)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--rank-to-drop", type=int, default=3)
    parser.add_argument("--second-rank-to-drop", type=int, default=5)
    parser.add_argument("--second-kill-offset", type=int, default=8)
    args = parser.parse_args()

    if torch.cuda.device_count() < args.world_size:
        print(
            f"need {args.world_size} GPUs, have {torch.cuda.device_count()}",
            file=sys.stderr,
        )
        sys.exit(1)

    out = run_one_run(
        strategy=args.strategy,
        model=args.model,
        scenario=args.scenario,
        world_size=args.world_size,
        n_before=args.n_before,
        n_after=args.n_after,
        n_warmup=args.n_warmup,
        batch=args.batch,
        rank_to_drop=args.rank_to_drop,
        second_rank_to_drop=args.second_rank_to_drop,
        second_kill_offset=args.second_kill_offset,
    )

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"wrote {args.out}")
    else:
        print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
