"""Run the parametric planner matrix and dump per-scenario CSVs.

Usage:
    .venv/bin/python scripts/run_matrix_simulation.py [--tier small|large] [--out DIR]

Reuses ``fluidft.sim.planner_scenarios.simulate_scenarios`` and
``write_artifacts``. The matrix generator lives at
``tests/fluidft/matrix/_generator.py`` so it stays close to the test
suite that consumes the same shape.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def _ensure_test_path() -> None:
    """Make ``tests.fluidft.matrix._generator`` importable from this script."""

    repo_root = Path(__file__).resolve().parent.parent
    tests_path = str(repo_root)
    if tests_path not in sys.path:
        sys.path.insert(0, tests_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--tier", choices=["small", "large"], default="small")
    parser.add_argument("--out", type=Path, default=Path("runs/matrix"))
    args = parser.parse_args()

    _ensure_test_path()
    from tests.fluidft.matrix import _generator
    from fluidft.sim.planner_scenarios import simulate_scenarios, write_artifacts

    scenarios = list(_generator.generate_scenarios(tier=args.tier))
    print(f"matrix tier={args.tier} scenarios={len(scenarios)}")

    started = time.perf_counter()
    rows = simulate_scenarios(tuple(scenarios))
    elapsed = time.perf_counter() - started
    print(f"simulate_scenarios: {elapsed:.2f}s for {len(rows)} rows")

    paths = write_artifacts(rows, args.out)
    print("artifacts:")
    for label, path in paths.items():
        print(f"  {label}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
