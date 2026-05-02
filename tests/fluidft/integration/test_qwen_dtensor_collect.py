"""Test the collect_qwen_dtensors helper introduced for HANDOFF §17.7 GPU runs.

This is CPU-only — the helper is purely a property walk over named_parameters.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _load_train_module():
    examples_dir = Path(__file__).resolve().parents[3] / "examples" / "qwen_1_5b"
    sys.path.insert(0, str(examples_dir))
    try:
        import importlib

        return importlib.import_module("train")
    finally:
        sys.path.remove(str(examples_dir))


def test_collect_qwen_dtensors_handles_plain_module():
    train = _load_train_module()

    import pytest
    pytest.importorskip("torch")
    from torch import nn

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(4, 4)

    model = Tiny()
    out = train.collect_qwen_dtensors(model)
    # No DTensor params; helper returns empty dict.
    assert out == {}


def test_collect_qwen_dtensors_handles_ddp_wrapper():
    train = _load_train_module()
    import pytest
    pytest.importorskip("torch")
    from torch import nn

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(4, 4)

    inner = Tiny()
    # Simulate a DDP-style wrapper that exposes a `.module`.
    wrapper = type("Wrapped", (), {"module": inner})()
    out = train.collect_qwen_dtensors(wrapper)
    assert out == {}


def test_maybe_parallelize_qwen_tp_returns_disabled_for_no_mesh():
    train = _load_train_module()
    out = train.maybe_parallelize_qwen_tp(model=object(), tp_mesh=None)
    assert out == {"enabled": False, "reason": "tp_size <= 1"}
