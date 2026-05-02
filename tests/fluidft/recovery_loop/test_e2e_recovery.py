"""End-to-end live recovery tests through the FluidFT planner+executor.

These differ from ``test_recovery_loop.py`` (which exercises the seam
primitives directly) by routing through ``fluid.recover()`` →
``RecoveryPlanExecutor.execute()``. The handlers do real work on real GPUs:

  - DP: ``REBUILD_GROUP`` activates a new ``dist.new_group(...)`` on survivors
  - PP: ``MIGRATE_PP_LAYERS`` runs ``PipelineRuntime.migrate_to`` over NCCL

This is the load-bearing claim that DP and PP transitions are live, not
planner-only.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


PYTHON = "/home/bq/projects/csproj/fluidft/vendor/pytorch/.venv/bin/python"
THIS_DIR = Path(__file__).parent
PROJECT_ROOT = "/home/bq/projects/csproj/fluidft"
WORLD_SIZE = 4


def _has_gpus() -> bool:
    try:
        import torch
        return torch.cuda.is_available() and torch.cuda.device_count() >= WORLD_SIZE
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not (Path(PYTHON).exists() and _has_gpus()),
    reason=f"requires {PYTHON} and >= {WORLD_SIZE} CUDA devices",
)


def _run(script: str, *, master_port: int, gpus: str, results_path: str,
         extra: list[str] | None = None) -> tuple[int, str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpus
    env["PYTHONPATH"] = PROJECT_ROOT + ":" + env.get("PYTHONPATH", "")
    env["NCCL_TIMEOUT"] = "60"
    cmd = [
        PYTHON, str(THIS_DIR / script),
        "--world-size", str(WORLD_SIZE),
        "--results", results_path,
        "--master-port", str(master_port),
    ]
    if extra:
        cmd.extend(extra)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    return proc.returncode, proc.stdout, proc.stderr


def _read(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


# --- DP --------------------------------------------------------------------

@pytest.fixture(scope="module")
def dp_e2e_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("dp_e2e") / "results.jsonl"
    rc, stdout, stderr = _run(
        "runner_dp_e2e.py", master_port=29870, gpus="0,1,2,3",
        results_path=str(out), extra=["--victim", "1"],
    )
    return {"rc": rc, "stdout": stdout, "stderr": stderr,
            "records": _read(str(out)) if Path(out).exists() else []}


def test_dp_e2e_planner_picks_drop_structural_unit(dp_e2e_run):
    if dp_e2e_run["rc"] != 0:
        pytest.fail(f"runner failed: {dp_e2e_run['stderr']}")
    planned = [r for r in dp_e2e_run["records"] if r.get("phase") == "planned"]
    assert planned, "no planned records"
    for r in planned:
        assert "drop_structural_unit" in r["plan_id"], (
            f"planner picked {r['plan_id']}, not drop_structural_unit"
        )
        assert r["cert_ok"], f"plan failed certification: {r}"


def test_dp_e2e_rebuild_group_activates_new_pg(dp_e2e_run):
    """The executor's REBUILD_GROUP must drive a real dist.new_group() — not
    just record specs. We check this via the op record's status field."""
    executed = [r for r in dp_e2e_run["records"] if r.get("phase") == "executed"]
    assert executed, "no executed records"
    for r in executed:
        assert r["rebuild_status"] == "activated", (
            f"rank {r['rank']}: expected REBUILD_GROUP status='activated', "
            f"got {r['rebuild_status']!r}"
        )
        assert r["handle_ids"], f"no handle_ids on rank {r['rank']}"


def test_dp_e2e_survivor_collective_succeeds_without_victim(dp_e2e_run):
    """A collective on the survivor process group must succeed with the
    correct result — the strongest proof the new group is real and routes
    around the failed rank."""
    survivor_records = [
        r for r in dp_e2e_run["records"]
        if r.get("phase") == "survivor_allreduce_ok"
    ]
    assert len(survivor_records) == WORLD_SIZE - 1, (
        f"expected {WORLD_SIZE - 1} survivor allreduce records, "
        f"got {len(survivor_records)}"
    )
    for r in survivor_records:
        assert r["ok"], f"rank {r['rank']} survivor allreduce mismatch: {r}"
        assert r["group_size"] == WORLD_SIZE - 1, (
            f"survivor group size wrong on rank {r['rank']}: {r['group_size']}"
        )


# --- PP --------------------------------------------------------------------

@pytest.fixture(scope="module")
def pp_e2e_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("pp_e2e") / "results.jsonl"
    rc, stdout, stderr = _run(
        "runner_pp_e2e.py", master_port=29880, gpus="4,5,6,7",
        results_path=str(out),
    )
    return {"rc": rc, "stdout": stdout, "stderr": stderr,
            "records": _read(str(out)) if Path(out).exists() else []}


def test_pp_e2e_planner_picks_pp_migrate(pp_e2e_run):
    if pp_e2e_run["rc"] != 0:
        pytest.fail(f"runner failed: {pp_e2e_run['stderr']}")
    planned = [r for r in pp_e2e_run["records"] if r.get("phase") == "planned"]
    assert planned, "no planned records"
    for r in planned:
        assert "pipeline_parallel:migrate" in r["plan_id"], (
            f"planner picked {r['plan_id']}, not pipeline_parallel:migrate"
        )
        assert r["cert_ok"], f"plan failed certification: {r}"


def test_pp_e2e_migrate_op_applied_with_real_bytes(pp_e2e_run):
    """The MIGRATE_PP_LAYERS handler must hit PipelineRuntime.migrate_to and
    move real bytes over NCCL — not return 'recorded'."""
    executed = [r for r in pp_e2e_run["records"] if r.get("phase") == "executed"]
    assert executed, "no executed records"
    total_bytes_sent = 0
    total_bytes_recvd = 0
    for r in executed:
        assert r["migrate_status"] == "applied", (
            f"rank {r['rank']}: expected status='applied', got {r['migrate_status']!r}"
        )
        d = r["migrate_detail"] or {}
        total_bytes_sent += d.get("bytes_sent", 0)
        total_bytes_recvd += d.get("bytes_recvd", 0)
    # In any single migration the total sent must equal total received
    # across all ranks.
    assert total_bytes_sent == total_bytes_recvd > 0, (
        f"PP migration bytes asymmetric or zero: "
        f"sent={total_bytes_sent}, recvd={total_bytes_recvd}"
    )


def test_pp_e2e_bit_exact_layer_migration(pp_e2e_run):
    """The strongest correctness assertion: a layer's parameter sum on the
    receiving rank after migration must equal the sum on the donor rank
    before migration. Anything else means bytes corrupted on the wire."""
    pre = {}
    post = {}
    for r in pp_e2e_run["records"]:
        if r.get("phase") == "pre_sums":
            for layer_idx, s in r["sums"].items():
                pre.setdefault(int(layer_idx), s)
        elif r.get("phase") == "post_sums":
            for layer_idx, s in r["sums"].items():
                post.setdefault(int(layer_idx), s)

    # Every layer in pre must appear in post (some on the same rank,
    # some on a new rank); the values must be bit-exact.
    for layer_idx, pre_sum in pre.items():
        assert layer_idx in post, (
            f"layer {layer_idx} disappeared after migration"
        )
        assert post[layer_idx] == pre_sum, (
            f"layer {layer_idx} sum changed: pre={pre_sum} post={post[layer_idx]} "
            f"— migration corrupted bytes"
        )


def test_pp_e2e_assignment_redistributed(pp_e2e_run):
    """The post-migration assignment must drop the victim and redistribute
    its layers to surviving ranks. Original was [0,0,1,1,2,2,3,3]; with
    rank 1 dropped, the layers should land on ranks {0, 2, 3}."""
    post_records = [r for r in pp_e2e_run["records"] if r.get("phase") == "post_sums"]
    assert post_records, "no post_sums records"
    new_assignments = {tuple(r["assignment"]) for r in post_records}
    assert len(new_assignments) == 1, (
        f"ranks disagree on new assignment: {new_assignments}"
    )
    new_assignment = new_assignments.pop()
    # Rank 1 must not appear in the new assignment.
    assert 1 not in new_assignment, (
        f"new assignment {new_assignment} still contains victim rank 1"
    )
    # All 8 layers must still be assigned.
    assert len(new_assignment) == 8
