from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


def _load_module():
    root = Path(__file__).resolve().parents[3]
    path = root / "scripts" / "summarize_qwen_1_5b_run.py"
    spec = importlib.util.spec_from_file_location("summarize_qwen_1_5b_run", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_qwen_1_5b_summary_artifacts_include_faults_and_csv(tmp_path):
    module = _load_module()
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    (run / "summary.json").write_text(
        json.dumps(
            {
                "job_id": "qwen-test",
                "model": "Qwen/Qwen2.5-1.5B-Instruct",
                "dataset": {"source": "gsm8k", "rows": 7473},
                "world_size": 2,
                "parallelism": {"dp": 2, "tp": 1},
                "steps": 2,
                "start_step": 1,
                "losses": [2.3],
                "restored_checkpoint": "step_1",
                "fluidft": {"qwen_tp": {"enabled": False, "reason": "tp_size <= 1"}},
            }
        )
    )
    (run / "env.json").write_text(json.dumps({"SLURM_JOB_ID": "123", "FLUID_JOB_ID": "qwen-test"}))
    (run / "checkpoints" / "registry.json").write_text(
        json.dumps({"records": [{"id": "step_1", "status": "committed"}]})
    )
    (run / "external_injector.jsonl").write_text(
        json.dumps({"kind": "sigkill_sent", "rank": 1, "pid": 99, "step": 1}) + "\n"
    )
    (run / "control_store.json").write_text(
        json.dumps(
            {
                "jobs": {
                    "qwen-test": {
                        "events": [{"kind": "loss", "rank": 1}],
                        "last_plan": {"selected": {"action": "restore_checkpoint"}},
                    }
                }
            }
        )
    )

    payload = module.summarize(run)
    paths = module.write_outputs(payload, run)

    assert payload["fault_event_count"] == 1
    assert payload["restored_checkpoint"] == "step_1"
    assert Path(paths["json"]).exists()
    assert Path(paths["csv"]).exists()
