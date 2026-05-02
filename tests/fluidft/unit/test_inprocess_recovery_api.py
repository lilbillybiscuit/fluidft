from __future__ import annotations

import pytest

import fluidft as fluid
from fluidft.runtime import current_survivors, force_shutdown_process_group, parse_rank_list


def test_parse_rank_list_and_current_survivors(monkeypatch) -> None:
    assert parse_rank_list("0, 2;3") == (0, 2, 3)
    monkeypatch.delenv("FLUIDFT_SURVIVORS", raising=False)
    monkeypatch.setenv("WORLD_SIZE", "4")
    assert current_survivors(failed_ranks=(1,)) == (0, 2, 3)
    monkeypatch.setenv("FLUIDFT_SURVIVORS", "2,3")
    assert current_survivors(failed_ranks=(1,), world_size=4) == (2, 3)


def test_force_shutdown_process_group_uses_available_method() -> None:
    calls = []

    class PG:
        def shutdown(self):
            calls.append("shutdown")

    result = force_shutdown_process_group(PG())

    assert result["status"] == "applied"
    assert result["method"] == "shutdown"
    assert calls == ["shutdown"]


def test_register_state_collects_dtensors_and_param_fqns() -> None:
    torch = pytest.importorskip("torch")

    class FakeDTensor:
        device_mesh = object()
        placements = ()

        def redistribute(self, *args, **kwargs):  # pragma: no cover - marker method
            return self

    model = torch.nn.Linear(2, 2)
    sess = fluid.session()
    state = sess.register_state(model=model, extra={"weight": FakeDTensor()})

    assert state["model"] is model
    assert "extra.weight" in sess._objects["dtensors"]
    assert sess._objects["param_fqns_by_id"]


def test_boundary_raises_recovery_requested_from_signal() -> None:
    sess = fluid.session()
    sess._objects["recovery_event"] = fluid.ResourceEvent.loss("1")

    with pytest.raises(fluid.RecoveryRequested) as exc:
        with sess.boundary("train_step", step=7):
            pass

    assert exc.value.step == 7
    assert exc.value.event.subject == "1"


def test_session_run_resumes_after_recovery(monkeypatch) -> None:
    monkeypatch.setenv("FLUIDFT_ALLOW_LIVE_GROUP_REBUILD", "1")
    policy = fluid.RecoveryPolicy(allow=[fluid.Allow.DropStructuralUnit])
    sess = fluid.session(policy=policy)
    sess.state = fluid.simple_dp_state(2, policy=policy)
    sess._objects["backend_adapter"] = fluid.PyTorchBackendAdapter(policy=policy, session=sess)
    calls = []

    def train(train_sess, _mesh, *, start_step, end_step):
        calls.append(start_step)
        for step in range(start_step, end_step):
            with train_sess.boundary("train_step", step=step):
                if step == 0 and len(calls) == 1:
                    train_sess._objects["recovery_event"] = fluid.ResourceEvent.loss("1")
            if len(calls) == 1:
                continue
        return "done"

    assert sess.run(train, total_steps=2) == "done"
    assert calls == [0, 1]
    assert sess._last_committed_step == 1
