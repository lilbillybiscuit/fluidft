from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import fluidft as fluid


REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = REPO_ROOT / "examples" / "qwen_1_5b" / "train.py"
POLICY = REPO_ROOT / "examples" / "qwen_1_5b" / "policy.yaml"
SBATCH = REPO_ROOT / "jobs" / "run_qwen_1_5b_fluid_rlc.sbatch"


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
    assert args.batch_size == 1
    assert args.max_len == 256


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
    assert "fluidft.runtime.coordinator" in text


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
