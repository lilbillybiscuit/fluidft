#!/usr/bin/env python3
"""HANDOFF §18.3 candidate explanation table.

Writes a markdown table per scenario showing each candidate's
valid/state-available/backend-realizable/cost/decision.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _check_status(items: list, name: str) -> str:
    for item in items:
        if item.get("name") == name:
            return "yes" if item.get("ok") else "no"
    return "—"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="runs/handoff_validation/planner_scenarios.json")
    parser.add_argument("--output", default="runs/handoff_validation/candidate_table.md")
    args = parser.parse_args(argv)

    data = json.loads(Path(args.input).read_text())
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines = ["# HANDOFF §18.3 Candidate Explanation Table\n"]
    for scenario in data["scenarios"]:
        lines.append(f"## Scenario: {scenario['id']}\n")
        lines.append(f"_{scenario['description']}_\n")
        lines.append("| Candidate | Valid? | State available? | Backend realizable? | Cost | Decision |")
        lines.append("|---|:-:|:-:|:-:|---:|---|")

        sel = scenario.get("selected") or {}
        sel_id = sel.get("id", "")
        # Selected first
        items = sel.get("certificate", {}).get("items", [])
        cost = sel.get("cost", {}).get("score", "")
        valid = _check_status(items, "C_LAYOUT_VALID")
        state_avail = _check_status(items, "C_STATE_AVAILABLE")
        backend_real = _check_status(items, "C_BACKEND_REALIZABLE")
        if scenario["ok"]:
            decision = "selected"
        else:
            decision = "fail_closed"
        lines.append(
            f"| {sel.get('action', '')} ({sel_id}) | {valid} | {state_avail} | {backend_real} | {cost} | **{decision}** |"
        )

        for rej in scenario.get("rejected", []):
            items = rej.get("certificate", {}).get("items", [])
            cost = rej.get("cost", {}).get("score", "")
            valid = _check_status(items, "C_LAYOUT_VALID")
            state_avail = _check_status(items, "C_STATE_AVAILABLE")
            backend_real = _check_status(items, "C_BACKEND_REALIZABLE")
            failed_names = sorted({i["name"] for i in items if not i["ok"]})
            decision = "rejected"
            if failed_names:
                decision = f"rejected ({', '.join(failed_names)})"
            lines.append(
                f"| {rej.get('action', '')} ({rej.get('id', '')}) | {valid} | {state_avail} | {backend_real} | {cost} | {decision} |"
            )
        lines.append("")
    out.write_text("\n".join(lines))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
