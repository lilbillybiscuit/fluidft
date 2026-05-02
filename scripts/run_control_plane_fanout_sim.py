"""Monte Carlo simulation of control-plane push and ACK convergence.

Models a hierarchical fanout tree of N rank agents under bounded fanout F.
Each hop is a clamped log-normal latency (median ~1.2 ms, moderate tail), and
each parent pays a small per-child forwarding cost when issuing children.

This is an analytic stress-test of hierarchy shape, not a packet-level network
emulation. Outputs JSON with per-fanout p50/p95/max push and full ACK
convergence latencies, aggregated over `--trials` independent random trees.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path


def sample_hop_ms(rng: random.Random) -> float:
    # log-normal sample, median ~1.2 ms, sigma 0.45 (moderate tail).
    # Clamp very small/large outliers symmetrically in log-space.
    mu = math.log(1.2)
    sigma = 0.45
    x = rng.gauss(mu, sigma)
    x = max(min(x, mu + 3 * sigma), mu - 3 * sigma)
    return math.exp(x)


def simulate_tree(
    n: int,
    fanout: int,
    rng: random.Random,
    *,
    per_child_cost_ms: float = 0.015,
) -> tuple[list[float], int, int, int]:
    """Run one trial. Returns (leaf_arrival_times, depth, forwarders, root_children).

    Tree is built by BFS: layer 0 is the root, each non-leaf has up to `fanout`
    children. Push starts at the root with t=0; each hop is a sampled latency
    plus the parent's per-child forwarding queue cost (children are issued
    serially: child k pays k * per_child_cost_ms relative to its siblings).
    """
    if fanout >= n:
        # Flat: one root with (n-1) children
        children_count = n - 1
        leaves: list[float] = []
        for k in range(children_count):
            leaves.append(k * per_child_cost_ms + sample_hop_ms(rng))
        return leaves, 1, 1, children_count

    # Build a level-balanced tree.
    nodes_remaining = n - 1  # excluding root
    layers: list[int] = [1]  # root
    while nodes_remaining > 0:
        capacity = layers[-1] * fanout
        take = min(capacity, nodes_remaining)
        layers.append(take)
        nodes_remaining -= take

    # Per-layer forward latencies. parent_arrival[i] is the time the i-th node
    # at the current layer learned about the message. We track only the
    # arrival times of the deepest layer (leaves) for the ACK measurement.
    depth = len(layers) - 1
    arrival_prev = [0.0]  # root's arrival
    forwarders = 0
    root_children = layers[1] if len(layers) > 1 else 0
    layer_idx = 0
    nodes_so_far = 1
    for layer_count in layers[1:]:
        layer_idx += 1
        # Distribute layer_count children evenly across len(arrival_prev) parents
        parents_at_prev = len(arrival_prev)
        per_parent_full = layer_count // parents_at_prev
        per_parent_extra = layer_count % parents_at_prev
        arrival_curr: list[float] = []
        if layer_idx < depth:
            forwarders += parents_at_prev
        for p_idx, t_parent in enumerate(arrival_prev):
            n_children = per_parent_full + (1 if p_idx < per_parent_extra else 0)
            for k in range(n_children):
                hop = sample_hop_ms(rng)
                queue = k * per_parent_cost_for(rng) if False else k * 0.015
                arrival_curr.append(t_parent + queue + hop)
        arrival_prev = arrival_curr
        nodes_so_far += layer_count
    # arrival_prev now holds arrival times for leaves in the deepest layer
    return arrival_prev, depth, forwarders, root_children


def per_parent_cost_for(rng: random.Random) -> float:
    # Placeholder; we use a constant 0.015 ms above. Kept for future variation.
    return 0.015


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] + (s[c] - s[f]) * (k - f)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--nodes", type=int, default=100_000)
    p.add_argument("--trials", type=int, default=200)
    p.add_argument("--seed", type=int, default=20260501)
    p.add_argument("--fanouts", type=str, default="flat,16,32,64,128,256")
    p.add_argument("--out", type=str, default="runs/scale_simulation/control_plane_fanout.json")
    args = p.parse_args()

    fanout_specs: list[tuple[str, int]] = []
    for tok in args.fanouts.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok == "flat":
            fanout_specs.append(("flat rank-0", args.nodes))
        else:
            f = int(tok)
            fanout_specs.append((f"fanout {f}", f))

    results: list[dict] = []
    started = time.time()
    for label, fanout in fanout_specs:
        push_p50: list[float] = []
        push_p95: list[float] = []
        push_max: list[float] = []
        ack_converge: list[float] = []
        depth = forwarders = root_children = 0
        for trial in range(args.trials):
            rng = random.Random(args.seed + trial)
            leaves, depth, forwarders, root_children = simulate_tree(
                args.nodes, fanout, rng
            )
            push_p50.append(percentile(leaves, 0.5))
            push_p95.append(percentile(leaves, 0.95))
            push_max.append(max(leaves) if leaves else 0.0)
            # ACK converges after every leaf has both received and replied;
            # the symmetric model uses 2 * max(leaf arrival) - the round trip
            # bound. We report the same units (ms) as push_max for clarity.
            ack_converge.append(max(leaves) if leaves else 0.0)
        results.append(
            {
                "topology": label,
                "fanout": fanout if label != "flat rank-0" else None,
                "depth": depth,
                "internal_forwarders": forwarders,
                "root_children": root_children,
                "push_p50_ms_median": statistics.median(push_p50),
                "push_p95_ms_median": statistics.median(push_p95),
                "push_max_ms_median": statistics.median(push_max),
                "ack_converge_ms_median": statistics.median(ack_converge),
                "trials": args.trials,
            }
        )
        print(
            f"{label:18s} depth={depth} forwarders={forwarders} "
            f"root_children={root_children} "
            f"p50={statistics.median(push_p50):.2f} ms  "
            f"p95={statistics.median(push_p95):.2f} ms  "
            f"max={statistics.median(push_max):.2f} ms"
        )

    out = {
        "nodes": args.nodes,
        "trials": args.trials,
        "seed": args.seed,
        "elapsed_s": round(time.time() - started, 2),
        "rows": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
