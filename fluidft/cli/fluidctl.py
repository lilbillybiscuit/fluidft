"""Command line client for FluidFT coordinator."""

from __future__ import annotations

import argparse
import json
import sys
from urllib import parse, request


def _json_request(method: str, url: str, body: dict | None = None):
    data = None if body is None else json.dumps(body).encode()
    req = request.Request(
        url,
        data=data,
        headers={"content-type": "application/json"},
        method=method,
    )
    with request.urlopen(req, timeout=10) as response:
        return json.loads(response.read().decode())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fluidctl")
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--job", default="default")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status")
    sub.add_parser("devices")
    sub.add_parser("layout")
    sub.add_parser("checkpoints")

    planner = sub.add_parser("planner")
    planner_sub = planner.add_subparsers(dest="planner_cmd", required=True)
    simulate = planner_sub.add_parser("simulate")
    simulate.add_argument("--layout", default=None, help="optional JSON/YAML layout scenario")
    simulate.add_argument("--events", default=None, help="optional JSON/YAML event scenario")
    simulate.add_argument("--out-dir", default=None, help="write JSON/CSV artifacts to this directory")

    inject = sub.add_parser("inject")
    inject_sub = inject.add_subparsers(dest="inject_cmd", required=True)
    loss = inject_sub.add_parser("loss")
    loss.add_argument("--rank", required=True, type=int)
    degrade = inject_sub.add_parser("degrade")
    degrade.add_argument("--rank", required=True, type=int)
    degrade.add_argument("--alpha", required=True, type=float)
    degrade.add_argument("--steps", type=int, default=None)

    ckpt = sub.add_parser("checkpoint")
    ckpt.add_argument("--id", default=None)
    ckpt.add_argument("--path", default=None)
    ckpt.add_argument("--step", type=int, default=0)
    ckpt.add_argument("--commit", action="store_true")

    plan = sub.add_parser("explain-plan")
    plan.add_argument("--event", default="{}")

    sub.add_parser("replan")
    lifecycle = sub.add_parser("plan")
    lifecycle.add_argument("plan_id")
    lifecycle.add_argument("action", choices=["prepare", "stage", "commit", "abort"])
    lifecycle.add_argument("--rank", type=int, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "planner" and args.planner_cmd == "simulate":
        from fluidft.sim import scenario_from_files, simulate_scenarios, write_artifacts

        if args.layout or args.events:
            if not (args.layout and args.events):
                raise SystemExit("--layout and --events must be provided together")
            results = simulate_scenarios([scenario_from_files(args.layout, args.events)])
        else:
            results = simulate_scenarios()
        payload = {"scenarios": results}
        if args.out_dir:
            payload["artifacts"] = write_artifacts(results, args.out_dir)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    base = args.url.rstrip("/")
    if args.cmd in {"status", "devices", "layout", "checkpoints"}:
        payload = _json_request("GET", f"{base}/v1/jobs/{args.job}/state")
        if args.cmd == "devices":
            payload = payload.get("ranks", {})
        elif args.cmd == "checkpoints":
            payload = payload.get("checkpoints", [])
        elif args.cmd == "layout":
            payload = {"epoch": payload.get("epoch"), "last_plan": payload.get("last_plan")}
        print(json.dumps(payload, indent=2, sort_keys=True))
        return
    if args.cmd == "inject":
        if args.inject_cmd == "loss":
            body = {"job_id": args.job, "kind": "loss", "rank": args.rank}
        else:
            body = {
                "job_id": args.job,
                "kind": "degrade",
                "rank": args.rank,
                "alpha": args.alpha,
                "steps": args.steps,
            }
        print(json.dumps(_json_request("POST", f"{base}/v1/events", body), indent=2, sort_keys=True))
        return
    if args.cmd == "checkpoint":
        checkpoint_id = args.id
        if args.commit:
            if checkpoint_id is None:
                latest = _json_request("GET", f"{base}/v1/jobs/{args.job}/latest-committed-checkpoint")
                checkpoint_id = latest["id"] if latest else None
            if checkpoint_id is None:
                raise SystemExit("--id is required when no committed checkpoint exists")
            payload = _json_request("POST", f"{base}/v1/jobs/{args.job}/checkpoints/{checkpoint_id}/commit", {})
        else:
            payload = _json_request(
                "POST",
                f"{base}/v1/jobs/{args.job}/checkpoints",
                {"checkpoint_id": checkpoint_id, "path": args.path, "step": args.step},
            )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return
    if args.cmd in {"explain-plan", "replan"}:
        event = json.loads(args.event) if args.cmd == "explain-plan" else {}
        payload = _json_request("POST", f"{base}/v1/jobs/{args.job}/plan/dry-run", {"event": event})
        print(json.dumps(payload, indent=2, sort_keys=True))
        return
    if args.cmd == "plan":
        body = {}
        if args.rank is not None:
            body["rank"] = args.rank
        payload = _json_request("POST", f"{base}/v1/jobs/{args.job}/plans/{args.plan_id}/{args.action}", body)
        print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1:])
