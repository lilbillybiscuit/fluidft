"""Generate the FluidFT handoff scenario coverage table.

No GPUs are required. This is a pure planner/certificate simulation over the
DP/TP/PP/CP/EP scenario matrix from the handoff.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fluidft.sim import simulate_scenarios, write_artifacts


def _write_markdown(results: list[dict], path: Path) -> None:
    rows = [
        "| Scenario | Event | Selected plan | Result | Rejected candidates | Fluid retained |",
        "| --- | --- | --- | --- | ---: | ---: |",
    ]
    for item in results:
        event = item["event"]
        selected = item["selected"]
        rows.append(
            "| "
            + " | ".join(
                [
                    f"`{item['id']}`",
                    f"{event['kind']} {event['subjects']}",
                    f"`{selected['id']}`",
                    "ok" if item["ok"] else "fail_closed",
                    str(len(item["rejected"])),
                    f"{float(item['capacity']['fluid_retained_capacity']):.3f}",
                ]
            )
            + " |"
        )
    path.write_text("\n".join(rows) + "\n")


def main() -> None:
    out_dir = Path("runs/plots")
    out_dir.mkdir(parents=True, exist_ok=True)
    results = simulate_scenarios()
    paths = write_artifacts(results, out_dir)
    md_path = out_dir / "fault_coverage.md"
    _write_markdown(results, md_path)
    print(md_path.read_text())
    print("artifacts:")
    for key, value in sorted(paths.items()):
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
