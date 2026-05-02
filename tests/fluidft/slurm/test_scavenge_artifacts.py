from __future__ import annotations

from pathlib import Path


def test_scavenge_validation_artifacts_exist():
    root = Path(__file__).resolve().parents[3]

    assert (root / "scripts" / "scan_scavenge_gpu.py").exists()
    assert (root / "jobs" / "run_fluidft_scavenge_gpu.sbatch").exists()
    assert (root / "docs" / "scavenge_gpu_validation.md").exists()


def test_scavenge_scanner_rejects_reserved_planned_and_allocated_nodes():
    import importlib.util
    import sys

    root = Path(__file__).resolve().parents[3]
    path = root / "scripts" / "scan_scavenge_gpu.py"
    spec = importlib.util.spec_from_file_location("scan_scavenge_gpu", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    text = "\n".join(
        [
            "NodeName=good Partitions=scavenge_gpu State=MIXED Gres=gpu:a5000:4 AllocTRES=cpu=1,gres/gpu:a5000=2 AvailableFeatures=a5000 ReservationName=",
            "NodeName=reserved Partitions=scavenge_gpu State=IDLE Gres=gpu:a100:4 AllocTRES= ReservationName=maint-window AvailableFeatures=a100",
            "NodeName=planned Partitions=scavenge_gpu State=MIXED+PLANNED Gres=gpu:rtx3090:4 AllocTRES=gres/gpu:rtx3090=1 ReservationName= AvailableFeatures=rtx3090",
            "NodeName=full Partitions=scavenge_gpu State=ALLOCATED Gres=gpu:v100:4 AllocTRES=gres/gpu:v100=4 ReservationName= AvailableFeatures=v100",
            "NodeName=other Partitions=gpu State=IDLE Gres=gpu:l40s:8 AllocTRES= ReservationName= AvailableFeatures=l40s",
        ]
    )

    summary = module.build_summary(text)

    assert summary["accepted_node_count"] == 2
    assert summary["eligible_node_count"] == 1
    assert summary["rejected_node_count"] == 3
    assert summary["free_gpus_by_model"] == {"a5000": 2}
    reasons = {node["node"]: node["reason"] for node in summary["rejected_nodes"]}
    assert reasons["reserved"].startswith("reservation:")
    assert reasons["planned"] == "bad_state:planned"
    assert "full" not in reasons


def test_scavenge_scanner_excludes_free_gpus_with_no_idle_cpus():
    import importlib.util
    import sys

    root = Path(__file__).resolve().parents[3]
    path = root / "scripts" / "scan_scavenge_gpu.py"
    spec = importlib.util.spec_from_file_location("scan_scavenge_gpu", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    text = "\n".join(
        [
            "NodeName=gpu-no-cpu Partitions=scavenge_gpu State=MIXED Gres=gpu:a5000:4 AllocTRES=cpu=8,gres/gpu:a5000=2 CPUTot=8 CPUAlloc=8 ReservationName=",
            "NodeName=gpu-with-cpu Partitions=scavenge_gpu State=MIXED Gres=gpu:a5000:4 AllocTRES=cpu=4,gres/gpu:a5000=2 CPUTot=8 CPUAlloc=4 ReservationName=",
        ]
    )

    summary = module.build_summary(text)

    assert summary["accepted_node_count"] == 2
    assert summary["eligible_node_count"] == 1
    assert summary["free_gpus_by_model"] == {"a5000": 2}
    nodes = {node["node"]: node for node in summary["accepted_nodes"]}
    assert nodes["gpu-no-cpu"]["schedulable"] is False
    assert nodes["gpu-no-cpu"]["reason"] == "no_idle_cpus"
    assert nodes["gpu-with-cpu"]["schedulable"] is True
