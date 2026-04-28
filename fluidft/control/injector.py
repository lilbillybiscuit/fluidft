"""External fault injector for the FluidFT coordinator."""

from __future__ import annotations

import argparse
import time

from fluidft.control import ControlClient


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-url", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--signal", default="SIGKILL")
    parser.add_argument("--after", type=float, default=0.0)
    parser.add_argument(
        "--wait-for-rank-registered",
        action="store_true",
        help="Delay the --after timer until the target sidecar has registered a PID.",
    )
    parser.add_argument("--wait-timeout", type=float, default=120.0)
    parser.add_argument("--wait-poll-interval", type=float, default=0.25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = ControlClient(
        args.control_url,
        run_id=args.run_id,
        timeout=args.wait_timeout + 5.0
        if args.wait_for_rank_registered
        else 2.0,
    )
    if args.wait_for_rank_registered:
        deadline = time.time() + args.wait_timeout
        while True:
            state = client.state()
            rank_state = (state or {}).get("ranks", {}).get(str(args.rank), {})
            if rank_state.get("pid") is not None:
                break
            if time.time() >= deadline:
                raise TimeoutError(
                    f"rank {args.rank} did not register a trainer process before fault"
                )
            time.sleep(args.wait_poll_interval)
    if args.after > 0:
        time.sleep(args.after)
    result = client.inject_kill(
        rank=args.rank,
        signal_name=args.signal,
    )
    print(result, flush=True)


if __name__ == "__main__":
    main()
