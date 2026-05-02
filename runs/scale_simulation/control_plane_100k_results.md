# 100k-Node Scale Simulation Notes

Date: 2026-05-01

This note records simulator-only results for FluidFT scale behavior at up to
100,000 ranks/devices. It is intended as a results appendix, not as a claim from
a real 100k-node deployment.

## What Was Simulated

Two simulations were run:

1. The existing planner scale sweep:
   `PYTHONPATH=. python3 scripts/run_scale_simulation.py --sizes 512 4096 16384 100000`
2. A deterministic Monte Carlo control-plane fanout model with 100,000 rank
   agents and 200 trials per fanout setting.

The planner sweep writes:

- `runs/scale_simulation/scale_summary.csv`
- `runs/scale_simulation/mechanism_freq.csv`
- `runs/scale_simulation/overview.json`

The control-plane fanout model uses a synthetic per-hop control-message delay
with median about 1.2 ms, a moderate log-normal tail, and a small 0.015 ms
per-child forwarding cost at each parent. This is a hierarchy-shape stress model,
not packet-level network emulation.

## Planner Sweep Summary

The existing planner simulator covers seven synthetic events per scale point:
single GPU loss, severe degradation, node loss, rack loss, join, preempt, and TP
axis loss. At 100,000 devices, the selected mechanisms were:

| Scenario | Selected action | Planner latency (ms) | Retained capacity | Ideal capacity | Smoothness gap |
| --- | --- | ---: | ---: | ---: | ---: |
| single GPU loss | `reshard` | 11870.74 | 0.87504 | 0.99999 | 0.12495 |
| severe degradation | `bypass_unit` | 479.06 | 1.00000 | 0.99999 | 0.00000 |
| node loss | `fail_closed` | 211.23 | 0.00000 | 0.99992 | 0.99992 |
| rack loss | `fail_closed` | 219.00 | 0.00000 | 0.99936 | 0.99936 |
| join one | `fail_closed` | 210.03 | 0.00000 | 1.00000 | 1.00000 |
| preempt one | `fail_closed` | 203.22 | 0.00000 | 1.00000 | 1.00000 |
| TP axis loss | `reshard` | 12003.99 | 0.87504 | 0.99999 | 0.12495 |

Mechanism frequency was stable across the tested sizes:

| Size | `bypass_unit` | `reshard` | `fail_closed` |
| ---: | ---: | ---: | ---: |
| 512 | 1 | 2 | 4 |
| 4096 | 1 | 2 | 4 |
| 16384 | 1 | 2 | 4 |
| 100000 | 1 | 2 | 4 |

The important interpretation is that the solver can instantiate the synthetic
100k layout and produce candidate plans, but the current policy/realization set
still fails closed for node/rack/join/preempt cases in this sweep. The two
reshard cases are also expensive at 100k, around 12 seconds in this Python
simulator. This should be treated as a planner/realization scalability target,
not as a production latency measurement.

## Control-Plane Fanout Summary

The new rank-0 default aggregator is a good Phase-1 default because it keeps the
implementation simple. It should not be interpreted as the final 100k-rank
production topology. The simulation below compares a flat rank-0 push against
bounded fanout trees.

| Topology | Depth | Internal forwarders | Root children | Max children per forwarder | Median p50 push (ms) | Median p95 push (ms) | Median max push (ms) | Median ACK converge (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| flat rank-0 | 1 | 1 | 99999 | 99999 | 751.20 | 1426.20 | 1503.50 | 1503.50 |
| fanout 16 | 5 | 6250 | 16 | 16 | 5.94 | 8.55 | 14.97 | 14.73 |
| fanout 32 | 4 | 3125 | 32 | 32 | 5.42 | 7.78 | 14.05 | 13.32 |
| fanout 64 | 3 | 1563 | 64 | 64 | 4.91 | 7.11 | 13.43 | 11.95 |
| fanout 128 | 3 | 782 | 128 | 128 | 5.59 | 7.95 | 14.07 | 11.77 |
| fanout 256 | 3 | 391 | 256 | 256 | 6.54 | 9.44 | 15.50 | 11.18 |

The flat reference is intentionally pessimistic but useful: it applies the same
per-child forwarding cost at rank 0 and ignores the practical cost of maintaining
100k open streams on the root. Even with that simplification, the root becomes
the bottleneck. The hierarchy keeps root fanout bounded and moves work to
intermediate forwarders.

The best shape in this synthetic model is around fanout 32-64:

- fanout 16 has excellent per-forwarder load but adds an extra level;
- fanout 32 and 64 keep root degree small and push p95 under 8 ms;
- fanout 128 and 256 reduce forwarder count but increase per-parent drain time;
- all tree shapes are dramatically better than flat rank-0 for 100k push/ACK
  convergence.

## Implications

For the current implementation:

- Rank-0 aggregator autostart is still the right Phase-1 default.
- The Phase-1 aggregator is a control-plane SPOF and a load bottleneck at 100k.
- The implementation should keep `after_seq` polling and SSE reconnect semantics
  because the hierarchy will depend on cursor-based replay.
- Plan submission and CAS-backed durable sequencing are compatible with the
  future tree: fanout nodes can forward ephemeral traffic, but durable
  `plan_*`, epoch, and resource events must still converge through the sequenced
  control log.

For the next scale phase:

- Introduce standby aggregator election separately from fanout. Standby election
  fixes availability; fanout fixes load and dissemination latency.
- Add node/rack aggregators with fanout around 32-64 as the initial production
  target.
- Keep etcd member count small, deterministic, and independent of rank count
  (1 for local, 3 or 5 for distributed runs).
- Do not route every heartbeat into the durable log. Heartbeats and routine
  boundary ticks should remain ephemeral or summarized.

## Limitations

- The planner sweep is synthetic and uses the current Python solver directly.
- The control-plane model is analytic Monte Carlo, not a real network or OS file
  descriptor benchmark.
- The model does not include TLS, authentication, request parsing overhead,
  kernel socket limits, slow consumers, packet loss, or process failure.
- The 100k planner results expose current fail-closed behavior for several event
  classes; those should be read as known gaps, not regressions.

## Raw Inputs

Planner outputs:

```text
runs/scale_simulation/scale_summary.csv
runs/scale_simulation/mechanism_freq.csv
runs/scale_simulation/overview.json
```

Control-plane simulation settings:

```text
nodes = 100000
trials = 200
seed = 20260501
fanouts = 16, 32, 64, 128, 256
per-hop delay = clamped log-normal, median approximately 1.2 ms
per-child forwarding cost = 0.015 ms
```
