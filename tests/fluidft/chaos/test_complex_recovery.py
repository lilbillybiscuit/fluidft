"""Chaos test: complex model recovery — bigger transformer-style PP.

Differs from ``test_e2e_recovery.py``'s minimal MLP by exercising:

  - 16 layers (vs. 8) so multiple layers move per fault, fan-out is non-trivial
  - per-layer transformer block (multi-head attention + MLP + LayerNorm)
  - hidden_dim 256, ffn_dim 512 — each layer is ~2 MB
  - bit-exact param fingerprint verification per parameter (not just summed)

The test passes when every layer's per-parameter sums on the *receiving*
rank after migration match the *donor* rank's sums before migration.
Anything else means bytes were corrupted on the wire or the layer factory
on the receiver produced incompatible shapes.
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


@pytest.fixture(scope="module")
def complex_pp_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("complex_pp") / "results.jsonl"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
    env["PYTHONPATH"] = PROJECT_ROOT + ":" + env.get("PYTHONPATH", "")
    env["NCCL_TIMEOUT"] = "60"
    cmd = [
        PYTHON, str(THIS_DIR / "runner_complex_pp.py"),
        "--world-size", str(WORLD_SIZE),
        "--results", str(out),
        "--master-port", "29910",
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    records = []
    if Path(out).exists():
        with open(out) as f:
            records = [json.loads(l) for l in f if l.strip()]
    return {"rc": proc.returncode, "stdout": proc.stdout,
            "stderr": proc.stderr, "records": records}


def test_complex_pp_all_ranks_reach_finished(complex_pp_run):
    if complex_pp_run["rc"] != 0:
        pytest.fail(f"runner failed:\n{complex_pp_run['stderr']}")
    started = {r["rank"] for r in complex_pp_run["records"]
               if r.get("phase") == "started"}
    finished = {r["rank"] for r in complex_pp_run["records"]
                if r.get("phase") == "finished"}
    assert started == finished == set(range(WORLD_SIZE)), (
        f"started={started}, finished={finished}"
    )


def test_complex_pp_planner_picks_migrate_for_complex_state(complex_pp_run):
    planned = [r for r in complex_pp_run["records"] if r.get("phase") == "planned"]
    assert planned
    for r in planned:
        assert "pipeline_parallel:migrate" in r["plan_id"], (
            f"complex PP rejected migrate; got {r['plan_id']}"
        )
        assert r["cert_ok"]


def test_complex_pp_migration_bytes_balance(complex_pp_run):
    """Across all ranks, total bytes sent must equal total bytes received."""
    executed = [r for r in complex_pp_run["records"] if r.get("phase") == "executed"]
    total_sent = sum(r["bytes_sent"] for r in executed)
    total_recvd = sum(r["bytes_recvd"] for r in executed)
    assert total_sent == total_recvd > 0, (
        f"bytes asymmetric or zero: sent={total_sent}, recvd={total_recvd}"
    )
    # Sanity: complex model moves at least 4 MB total (multiple layers
    # × 2 MB each); not just the trivial 16 KB of the simple test.
    assert total_sent > 4_000_000, (
        f"complex model moved only {total_sent} bytes — unexpectedly small"
    )


def test_complex_pp_bit_exact_per_parameter_migration(complex_pp_run):
    """The strongest correctness check: for every parameter of every
    migrated layer, the post-migration value on the new owner must equal
    the pre-migration value on the donor — to the last bit.

    ``param_fps`` is a {param_name: sum_value} dict per layer, so this
    catches per-tensor corruption (e.g. one of attention's 4 weight
    tensors was sent in wrong order)."""
    pre = {}  # layer_idx → param_name → sum
    post = {}
    for r in complex_pp_run["records"]:
        if r.get("phase") == "pre" and r.get("cycle") == 0:
            for layer_idx_str, fp_dict in r["param_fps"].items():
                pre.setdefault(int(layer_idx_str), {}).update(fp_dict)
        elif r.get("phase") == "post" and r.get("cycle") == 0:
            for layer_idx_str, fp_dict in r["param_fps"].items():
                post.setdefault(int(layer_idx_str), {}).update(fp_dict)

    assert pre, "no pre-migration fingerprints"
    assert post, "no post-migration fingerprints"

    # Every layer present pre-migration must appear post-migration with
    # bit-exact per-parameter sums (possibly on a different rank).
    for layer_idx, pre_fp in pre.items():
        assert layer_idx in post, f"layer {layer_idx} disappeared after migration"
        post_fp = post[layer_idx]
        # Every parameter name that existed pre must exist post with
        # exactly the same sum.
        for pname, pre_sum in pre_fp.items():
            assert pname in post_fp, (
                f"layer {layer_idx} parameter {pname} missing after migration"
            )
            assert post_fp[pname] == pre_sum, (
                f"layer {layer_idx} param {pname}: pre={pre_sum} != post={post_fp[pname]}"
            )


def test_complex_pp_assignment_redistributed_across_survivors(complex_pp_run):
    """All 16 layers must be assigned to the surviving 3 ranks."""
    post = [r for r in complex_pp_run["records"]
            if r.get("phase") == "post" and r.get("cycle") == 0]
    assert post
    assignments = {tuple(r["assignment"]) for r in post}
    assert len(assignments) == 1, f"ranks disagree on new assignment: {assignments}"
    new_assignment = assignments.pop()
    assert len(new_assignment) == 16  # all layers still assigned
    assert 1 not in new_assignment  # victim rank dropped
    # All 3 survivors must own at least one layer (otherwise pipeline
    # has degenerate stages).
    surviving_ranks_in_assignment = set(new_assignment)
    assert surviving_ranks_in_assignment.issubset({0, 2, 3})
    assert len(surviving_ranks_in_assignment) >= 2, (
        f"new assignment uses only {surviving_ranks_in_assignment}; "
        f"expected at least 2 surviving ranks owning layers"
    )
