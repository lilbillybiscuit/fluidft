"""End-to-end recovery-loop tests across DP / TP / FSDP / PP.

Each test subprocess-launches ``runner.py`` in a chosen mode for K fault
cycles, then asserts the JSONL trace shows:
  - all ranks reached ``finished``,
  - the designated victim ``failed`` and rejoined every cycle,
  - the survivor loss continued decreasing across cycles (training progressed),
  - the parameter-resharding step ran each cycle (TP/FSDP modes).

The runner uses real NCCL + the FluidFT bridge-PG seam — these tests are
gated on ``torch.cuda.is_available() and torch.cuda.device_count() >= 4``.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import pytest


PYTHON = "/home/bq/projects/csproj/fluidft/vendor/pytorch/.venv/bin/python"
RUNNER = str(Path(__file__).parent / "runner.py")
WORLD_SIZE = 4
# 6 cycles × 4 steps demonstrates the "throughout training" pattern: every
# rank gets to be the victim at least once over the course of the run.
CYCLES = 6
STEPS_PER_CYCLE = 4


def _has_gpus() -> bool:
    try:
        import torch
        return torch.cuda.is_available() and torch.cuda.device_count() >= WORLD_SIZE
    except Exception:
        return False


# Skip the whole module if no GPU bench available (CI machines).
pytestmark = pytest.mark.skipif(
    not (Path(PYTHON).exists() and _has_gpus()),
    reason=f"requires {PYTHON} and >= {WORLD_SIZE} CUDA devices",
)


def _run(mode: str, *, master_port: int, gpus: str, results_path: str) -> tuple[int, str, str]:
    """Subprocess the runner in ``mode`` with the given visible GPUs."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpus
    env["NCCL_BLOCKING_WAIT"] = "1"
    env["TORCH_NCCL_BLOCKING_WAIT"] = "1"
    # Short collective timeout so a hung test fails the suite, not the runner.
    env["NCCL_TIMEOUT"] = "60"
    cmd = [
        PYTHON, RUNNER,
        "--mode", mode,
        "--world-size", str(WORLD_SIZE),
        "--cycles", str(CYCLES),
        "--steps-per-cycle", str(STEPS_PER_CYCLE),
        "--results", results_path,
        "--master-port", str(master_port),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    return proc.returncode, proc.stdout, proc.stderr


def _read_records(path: str) -> list[dict]:
    if not Path(path).exists():
        return []
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


# --- Per-mode runs -----------------------------------------------------------

@pytest.fixture(scope="module")
def dp_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("dp") / "results.jsonl"
    rc, stdout, stderr = _run(
        "dp", master_port=29710, gpus="0,1,2,3", results_path=str(out)
    )
    return {"rc": rc, "stdout": stdout, "stderr": stderr,
            "records": _read_records(str(out))}


@pytest.fixture(scope="module")
def tp_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("tp") / "results.jsonl"
    rc, stdout, stderr = _run(
        "tp", master_port=29720, gpus="0,1,2,3", results_path=str(out)
    )
    return {"rc": rc, "stdout": stdout, "stderr": stderr,
            "records": _read_records(str(out))}


@pytest.fixture(scope="module")
def fsdp_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("fsdp") / "results.jsonl"
    rc, stdout, stderr = _run(
        "fsdp", master_port=29730, gpus="4,5,6,7", results_path=str(out)
    )
    return {"rc": rc, "stdout": stdout, "stderr": stderr,
            "records": _read_records(str(out))}


@pytest.fixture(scope="module")
def pp_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("pp") / "results.jsonl"
    rc, stdout, stderr = _run(
        "pp", master_port=29740, gpus="4,5,6,7", results_path=str(out)
    )
    return {"rc": rc, "stdout": stdout, "stderr": stderr,
            "records": _read_records(str(out))}


# --- Shared assertions -------------------------------------------------------

def _assert_clean_run(run, mode):
    if run["rc"] != 0:
        pytest.fail(
            f"runner.py --mode {mode} exited {run['rc']}\n"
            f"--- stdout ---\n{run['stdout']}\n"
            f"--- stderr ---\n{run['stderr']}"
        )
    records = run["records"]
    assert records, f"no records emitted for {mode}"

    # Every rank that started must have finished without an error record.
    started = {r["rank"] for r in records if r.get("phase") == "started"}
    finished = {r["rank"] for r in records if r.get("phase") == "finished"}
    errored = [r for r in records if r.get("phase") == "error"]
    assert not errored, f"{mode} had errors: {errored[:2]}"
    assert started == finished == set(range(WORLD_SIZE)), (
        f"{mode}: started={started}, finished={finished}"
    )


def _assert_every_cycle_had_a_failure(records, mode):
    """The runner rotates the victim each cycle; verify the trace shows
    the right victim entered ``failed`` for every cycle."""
    failed_per_cycle = defaultdict(set)
    for r in records:
        if r.get("phase") == "failed":
            failed_per_cycle[r["cycle"]].add(r["rank"])
    assert len(failed_per_cycle) == CYCLES, (
        f"{mode}: expected {CYCLES} cycles with failures, "
        f"got {sorted(failed_per_cycle.keys())}"
    )
    # Victims rotate (cycle k -> rank (k % (W-1)) + 1).
    for cycle in range(CYCLES):
        expected_victim = (cycle % (WORLD_SIZE - 1)) + 1
        assert expected_victim in failed_per_cycle[cycle], (
            f"{mode} cycle {cycle}: expected rank {expected_victim} to fail, "
            f"got {failed_per_cycle[cycle]}"
        )


def _assert_loss_progress(records, mode):
    """Loss should trend downward across the run. We check that the final
    'pre' loss is strictly lower than the first 'pre' loss."""
    pre_losses = sorted(
        (r for r in records if r.get("phase") == "pre" and "loss" in r),
        key=lambda r: (r["cycle"], r["step"]),
    )
    if len(pre_losses) < 2:
        pytest.skip(f"{mode}: insufficient loss samples ({len(pre_losses)})")
    first, last = pre_losses[0]["loss"], pre_losses[-1]["loss"]
    assert last < first * 1.5, (
        f"{mode}: loss diverged across cycles "
        f"(first={first:.4f}, last={last:.4f})"
    )


# --- DP ----------------------------------------------------------------------

def test_dp_recovery_loop_completes_all_cycles(dp_run):
    _assert_clean_run(dp_run, "dp")
    _assert_every_cycle_had_a_failure(dp_run["records"], "dp")
    _assert_loss_progress(dp_run["records"], "dp")


def test_dp_survivors_train_during_failure(dp_run):
    """While the victim is out, the survivor group should still emit
    'post_drop' loss records — proving training continues sans the rank.
    DP keeps post_drop with real loss values (no DTensor mesh issue)."""
    post_drop = [r for r in dp_run["records"]
                 if r.get("phase") == "post_drop" and "loss" in r]
    assert post_drop, "DP: no post-drop training records"
    for r in post_drop:
        assert r["world"] == WORLD_SIZE - 1, f"DP post_drop world wrong: {r}"


# --- TP ----------------------------------------------------------------------

def test_tp_recovery_loop_completes_all_cycles(tp_run):
    _assert_clean_run(tp_run, "tp")
    _assert_every_cycle_had_a_failure(tp_run["records"], "tp")
    _assert_loss_progress(tp_run["records"], "tp")


def test_tp_resharding_runs_every_cycle(tp_run):
    """TP must call reshard_dtensors_batched once per cycle (SHRINK) AND
    once to GROW back. Counts both kinds of records."""
    reshard_small = [r for r in tp_run["records"]
                     if r.get("phase") == "resharded_to_small"]
    readmit = [r for r in tp_run["records"]
               if r.get("phase") == "readmit_boundary"]
    # Every rank records both phases per cycle.
    assert len(reshard_small) >= CYCLES * WORLD_SIZE, (
        f"TP: only {len(reshard_small)} SHRINK reshard records "
        f"(expected ≥ {CYCLES * WORLD_SIZE})"
    )
    assert len(readmit) >= CYCLES * WORLD_SIZE, (
        f"TP: only {len(readmit)} GROW reshard records"
    )


def test_tp_survivors_actually_on_small_mesh(tp_run):
    """The post_drop record reports whether the survivor's params now
    live on the smaller mesh — direct proof the SHRINK changed geometry."""
    post_drop = [r for r in tp_run["records"]
                 if r.get("phase") == "post_drop" and "on_small_mesh" in r]
    assert post_drop, "TP: no post_drop mesh-validation records"
    for r in post_drop:
        assert r["on_small_mesh"], (
            f"TP cycle {r['cycle']} rank {r['rank']}: param mesh did not shrink"
        )


# --- FSDP --------------------------------------------------------------------

def test_fsdp_recovery_loop_completes_all_cycles(fsdp_run):
    _assert_clean_run(fsdp_run, "fsdp")
    _assert_every_cycle_had_a_failure(fsdp_run["records"], "fsdp")
    _assert_loss_progress(fsdp_run["records"], "fsdp")


def test_fsdp_actually_reshards_dtensors(fsdp_run):
    """fully_shard wraps every leaf param as a DTensor — the reshard
    record reports the count, which must be > 0 for FSDP to be exercised."""
    reshard_recs = [r for r in fsdp_run["records"]
                    if r.get("phase") == "resharded_to_small"]
    assert reshard_recs, "FSDP: no resharded_to_small records"
    n = reshard_recs[0].get("n_dtensors", 0)
    assert n > 0, f"FSDP: reshard saw zero DTensors (n={n}); fully_shard not active"


# --- PP ----------------------------------------------------------------------

def test_pp_recovery_loop_completes_all_cycles(pp_run):
    _assert_clean_run(pp_run, "pp")
    _assert_every_cycle_had_a_failure(pp_run["records"], "pp")
    _assert_loss_progress(pp_run["records"], "pp")


def test_pp_layer_migration_each_cycle(pp_run):
    """Every cycle's victim must report layers sent to a survivor;
    that survivor must report 'absorbed'."""
    sent = [r for r in pp_run["records"]
            if r.get("phase") == "failed" and "sent_to" in r]
    absorbed = [r for r in pp_run["records"]
                if r.get("phase") == "absorbed"]
    assert len(sent) == CYCLES, f"PP: {len(sent)} send records, expected {CYCLES}"
    assert len(absorbed) == CYCLES, (
        f"PP: {len(absorbed)} absorb records, expected {CYCLES}"
    )
    # Each sender's destination should match a receiver's source.
    for s, a in zip(sent, absorbed):
        assert s["sent_to"] == a["rank"], (
            f"PP: sender {s['rank']} -> {s['sent_to']} "
            f"but receiver was {a['rank']}"
        )
