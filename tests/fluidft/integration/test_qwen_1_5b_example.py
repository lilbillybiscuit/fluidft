from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

import fluidft as fluid


REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = REPO_ROOT / "examples" / "qwen_1_5b" / "train.py"
POLICY = REPO_ROOT / "examples" / "qwen_1_5b" / "policy.yaml"
SBATCH = REPO_ROOT / "jobs" / "run_qwen_1_5b_fluidft.sbatch"
INJECTOR = REPO_ROOT / "scripts" / "external_failure_injector.py"
GSM8K = REPO_ROOT.parent / "rltest" / "data" / "gsm8k" / "train.parquet"


def load_example_module():
    spec = importlib.util.spec_from_file_location("qwen_1_5b_train", EXAMPLE)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_qwen_1_5b_example_defaults_to_qwen_1_5b():
    module = load_example_module()
    args = module.parse_args([])

    assert module.DEFAULT_MODEL == "Qwen/Qwen2.5-1.5B-Instruct"
    assert args.model == module.DEFAULT_MODEL
    assert args.data_parquet.endswith("rltest/data/gsm8k/train.parquet")
    assert args.batch_size == 1
    assert args.max_len == 256
    assert args.dp_groups == 0
    assert args.tp_size == 1


def test_qwen_1_5b_parallel_mesh_registers_all_axes():
    module = load_example_module()
    args = module.parse_args(["--dp-groups", "2", "--tp-size", "2", "--pp-size", "1"])

    mesh, layout = module.build_parallel_mesh(4, args)

    assert layout == {"dp": 2, "tp": 2, "pp": 1, "cp": 1, "ep": 1}
    assert mesh.axis_names == ("dp", "tp", "pp", "cp", "ep")
    assert mesh.shape == (2, 2, 1, 1, 1)


def test_qwen_1_5b_loads_gsm8k_parquet_when_available():
    pytest.importorskip("pandas")
    if not GSM8K.exists():
        pytest.skip(f"GSM8K parquet is not present: {GSM8K}")
    module = load_example_module()

    rows, info = module.load_examples(None, str(GSM8K))

    assert info["kind"] == "gsm8k_parquet"
    assert info["rows"] == len(rows)
    assert rows[0]["prompt"]
    assert rows[0]["response"]


def test_qwen_1_5b_policy_loads():
    policy = fluid.RecoveryPolicy.from_yaml(POLICY)

    assert policy.preserve["params"].value == "exact"
    assert policy.preserve["sampler"].value == "replayable"
    assert policy.allows("rebalance_work")
    assert policy.allows("restore_checkpoint")


def test_qwen_1_5b_sbatch_is_wired_to_scavenge_gpu():
    text = SBATCH.read_text()

    assert "#SBATCH --partition=scavenge_gpu" in text
    assert "Qwen/Qwen2.5-1.5B-Instruct" in text
    assert "examples/qwen_1_5b/train.py" in text
    assert "torch.distributed.run" in text
    assert "--max-restarts" in text
    assert "fluidft.runtime.coordinator" in text
    assert "scripts/external_failure_injector.py" in text
    assert "--data-parquet" in text
    assert "NPROC_PER_NODE=\"${NPROC_PER_NODE:-2}\"" in text
    assert "DP_GROUPS=\"${DP_GROUPS:-2}\"" in text
    assert "--tp-size" in text


def test_external_failure_injector_is_real_sigkill_sidecar():
    text = INJECTOR.read_text()

    assert "MockEventSource" not in text
    assert "os.kill" in text
    assert "signal.SIGKILL" in text


def test_qwen_1_5b_example_compiles():
    result = subprocess.run(
        [sys.executable, "-m", "py_compile", str(EXAMPLE)],
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=30,
    )

    assert result.returncode == 0, result.stdout
