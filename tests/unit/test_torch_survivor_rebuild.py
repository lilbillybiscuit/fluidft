from __future__ import annotations

from fluidft.backend.torch import backend as torch_backend
from fluidft.backend.torch.backend import PyTorchBackend


def test_rebuild_groups_passes_local_sync_for_survivor_rebuild(monkeypatch):
    calls = {}

    def fake_rebuild_groups(*, specs, use_split=True, local_sync=False):
        calls["specs"] = specs
        calls["use_split"] = use_split
        calls["local_sync"] = local_sync
        return 0.0, {"dp_after": "survivor-pg"}

    monkeypatch.setattr(torch_backend._ops, "rebuild_groups", fake_rebuild_groups)

    backend = PyTorchBackend()
    groups = backend.rebuild_groups(
        {
            "specs": ["spec"],
            "use_split": False,
            "local_sync": True,
        }
    )

    assert groups == {"dp_after": "survivor-pg"}
    assert backend.active_pg == "survivor-pg"
    assert calls == {
        "specs": ["spec"],
        "use_split": False,
        "local_sync": True,
    }
    assert backend.op_log[-1] == (
        "rebuild_groups",
        {"n_specs": 1, "use_split": False, "local_sync": True},
    )
