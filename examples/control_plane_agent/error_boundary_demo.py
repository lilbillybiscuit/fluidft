"""Show where FluidFT boundary errors propagate and where they are recorded.

Run from the repository root:

    PYTHONPATH=. python3 examples/control_plane_agent/error_boundary_demo.py
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import traceback
from pathlib import Path

import fluidft as flft


def configure_logging(level: str) -> logging.Logger:
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    return logging.getLogger("fluidft.error-boundary-demo")


def log_control_events(logger: logging.Logger, sess: flft.FluidSession) -> None:
    control = sess.control_plane
    if control is None:
        logger.info("control plane disabled")
        return
    events = control.events_after(0)
    logger.info("control events after seq=0 (%d event(s)):", len(events))
    for event in events:
        logger.info(
            "  seq=%s kind=%s rank=%s payload_keys=%s",
            event.get("seq"),
            event.get("kind"),
            event.get("rank"),
            sorted(str(key) for key in event.keys()),
        )


def log_generated_files(logger: logging.Logger, job: str) -> None:
    run_dir = Path("/tmp/fluidft") / job
    logger.info("runtime log directory: %s", run_dir)
    for name in ("aggregator.log", "rank-0.agent.log"):
        path = run_dir / name
        if not path.exists():
            logger.info("%s does not exist", path)
            continue
        text = path.read_text().strip()
        logger.info("%s contents:%s%s", path, "\n" if text else " ", text or "<empty>")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", default="error-boundary-demo")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logger = configure_logging(args.log_level)

    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("FLUIDFT_CONTROL_STORE", "memory")

    logger.info("starting FluidFT session with control='auto'")
    with flft.session(control="auto", control_store="memory", job_name=args.job) as sess:
        logger.info("session entered; global_step=%s", sess.global_step)
        logger.info("control membership: %s", sess.control_plane.membership() if sess.control_plane else None)

        logger.info("entering successful boundary")
        with sess.boundary("train_step", step=0):
            logger.info("inside successful boundary; doing work")
        logger.info("successful boundary committed; global_step=%s", sess.global_step)

        logger.info("entering failing boundary")
        try:
            with sess.boundary("train_step", step=1):
                logger.info("inside failing boundary; about to raise")
                raise RuntimeError("synthetic trainer failure inside FluidFT boundary")
        except RuntimeError as exc:
            logger.exception("training loop caught propagated boundary exception")
            logger.info("after failed boundary; global_step=%s", sess.global_step)
            if sess.control_plane is not None:
                event = sess.control_plane.event(
                    "resource_event_recorded",
                    resource_event_kind="loss",
                    subject="rank-0",
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    traceback="".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
                )
                logger.info("emitted resource_event_recorded: %s", event)
            decision = sess.recover(flft.ResourceEvent.loss("rank-0"))
            logger.info(
                "local recovery decision: ok=%s action=%s explanation=%s",
                decision.ok,
                decision.plan.action,
                decision.plan.explanation,
            )

        log_control_events(logger, sess)

    logger.info("session exited")
    log_generated_files(logger, args.job)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
