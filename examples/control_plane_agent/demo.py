"""Minimal demo for the lightweight FluidFT control-plane agent."""

from __future__ import annotations

import argparse

import fluidft as flft


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", default=None)
    parser.add_argument("--job", default="control-plane-agent-demo")
    parser.add_argument(
        "--control-store",
        default="memory",
        choices=["memory", "auto-etcd", "external-etcd"],
    )
    args = parser.parse_args()

    with flft.session(
        control="auto",
        bootstrap_addr=args.bootstrap,
        job_name=args.job,
        control_store=args.control_store,
    ) as sess:
        control = sess.control_plane
        assert control is not None
        started = control.event("demo_started", message="hello from FluidFT agent")
        prepared = control.submit_plan(
            plan_id="demo-plan",
            base_log_seq=int(started.get("seq", 0)) if started else 0,
            base_membership_epoch=0,
            base_layout_epoch=0,
            events_covered=[],
            target_layout_summary={"demo": True},
            certificate={"demo": True},
            cost={"score": 0.0},
            runtime_steps=[],
        )
        if prepared and prepared.get("kind") == "plan_prepared":
            control.ack_plan("demo-plan", action="stage")
            control.ack_plan("demo-plan", action="commit")
        print("FluidFT control-plane agent demo event sent")


if __name__ == "__main__":
    main()
