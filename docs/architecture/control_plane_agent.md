# Lightweight Control Plane Agent

FluidFT's lightweight Phase-1 control plane uses an auto-started per-rank agent
as the transport boundary between trainer code and distributed coordination.
Rank 0 also starts the default bootstrap/aggregator unless a bootstrap address
is passed explicitly. The trainer keeps using the `ControlPlane` facade; the
facade talks to a local `fluidft-agent` over Unix-socket HTTP/JSON.

```mermaid
flowchart LR
  subgraph rank0 [Rank 0]
    trainer0["Trainer"] -->|"Unix-socket HTTP"| agent0["fluidft-agent"]
    agent0 -->|"HTTP/SSE"| aggregator0["rank-0 aggregator/bootstrap"]
    aggregator0 -->|"CAS append"| log["control log (memory or etcd)"]
  end
  subgraph rank1 [Rank 1]
    trainer1["Trainer"] -->|"Unix-socket HTTP"| agent1["fluidft-agent"]
    agent1 -->|"HTTP/SSE via MASTER_ADDR"| aggregator0
  end
```

## Responsibilities

- The trainer emits boundary phases, recovery proposals, command acks, and
  telemetry through `ControlPlane`.
- The rank agent owns local delivery, stream reconnect, upstream forwarding, and
  a small replay cursor.
- Rank 0's aggregator assigns the first parent route and initial `after_seq`.
- The aggregator receives child events, streams commands to children, validates
  plan submissions against the log, and writes durable records.
- The planner, executor, and backend adapters do not import the agent transport
  and do not change their semantics.

## Local Protocol

The trainer-to-agent protocol is HTTP/JSON over a Unix socket:

```text
POST /v1/events
GET  /v1/events?after=<seq>
GET  /v1/events/stream?after=<seq>
GET  /v1/commands?after=<seq>
GET  /v1/commands/stream?after=<seq>
POST /v1/commands/ack
GET  /v1/membership
GET  /healthz
```

SSE is the push path. Stream endpoints use bounded long-poll semantics: they
wait up to `FLUIDFT_STREAM_TIMEOUT_S` for records after `after`, emit SSE
keep-alive comments while waiting, then close so the client can reconnect with
the latest cursor. Poll fallback is always `GET ...?after=<seq>`.

## Upstream Protocol

Rank agents use HTTP/JSON plus SSE to talk to the assigned parent:

```text
POST /v1/join
POST /v1/events
GET  /v1/events?after=<seq>
GET  /v1/events/stream?after=<seq>
GET  /v1/commands/stream?rank=<rank>&after=<seq>
POST /v1/commands/ack
POST /v1/route/heartbeat
```

Every event and command carries `run_id`, `rank`, `epoch`, `seq`, `event_id`,
`kind`, and `payload`. The receiver deduplicates by `event_id` and catches up by
`seq`.

## Bootstrap Flow

```text
torchrun python train.py
FluidSession.__enter__
  -> read RANK/WORLD_SIZE/LOCAL_RANK
  -> if RANK=0 and no bootstrap address, start rank-0 aggregator
  -> spawn fluidft-agent
  -> wait for local /healthz
  -> agent joins bootstrap
  -> bootstrap returns parent + after_seq
  -> trainer registers with local agent
```

Nonzero ranks derive the bootstrap URL from `FLUIDFT_BOOTSTRAP_ADDR` or
`MASTER_ADDR:FLUIDFT_CONTROL_PORT`. The default user experience remains a normal
training launch. `fluidrun` can pre-spawn or supervise agents later, but it is
not required for Phase 1.

## Control Store Modes

- `memory`: in-process control log for tests and local no-etcd demos.
- `auto-etcd`: FluidFT selects 1/3/5 deterministic members, starts etcd on the
  selected ranks, and rank 0 connects the aggregator to the selected client
  endpoints. Single-node runs fall back to memory if `etcd` is unavailable.
- `external-etcd`: the user provides `FLUIDFT_ETCD_ENDPOINTS`; FluidFT only
  connects the aggregator.

Managed etcd member selection is deterministic for `(run_id, world_size)` and
prefers at most one member per host when topology is available. etcd data
directories are run-scoped by default.

## Durable Plan Submission

Ranks do not directly commit layout transitions. A proposer submits
`plan_submitted` with its base log sequence, base membership/layout epochs,
covered event ids, target layout summary, certificate summary, and cost. The
aggregator validates that no invalidating durable event landed after
`base_log_seq`, appends `plan_prepared`, waits for stage/commit ACKs, and then
appends `plan_committed` only if CAS on the durable membership/layout epochs
succeeds.

The durable lifecycle follows `PlanState`:

```text
DRAFT -> PREPARED -> STAGED -> COMMITTING -> COMMITTED
```

`ABORTED` and `FAILED` are terminal exits. The aggregator never re-runs the
planner or mutates a submitted plan; if the log invalidates the plan, it appends
`plan_rejected` and the proposer must re-certify and resubmit.

Durable events include rank joins/leaves, resource events, recovery requests,
plan lifecycle transitions, epoch changes, policy/capability changes,
checkpoint commits, and trainer exits. Heartbeats, routine boundary phases,
route heartbeats, metrics, and command delivery samples stay ephemeral.

## Failure Behavior

- If the local SSE stream breaks, the trainer-side client polls the local agent
  by `after_seq` while reconnecting.
- If the rank agent dies, `FluidSession` restarts it at the next safe boundary
  and the agent rejoins bootstrap.
- If the rank-0 aggregator dies, Phase 1 treats loss as an outage. Phase 2 will
  add standby aggregator election from etcd state.
- If etcd is unavailable, no new durable commits are accepted. Ephemeral status
  may still be served as stale.

## Scale Tiers

Phase 1 uses rank 0 as the only bootstrap/aggregator. Phase 2 adds standby
aggregator election and backup parents. Phase 3 adds node or rack aggregators.
Phase 4 uses a multi-level tree for 100k+ ranks. SWIM/memberlist and
Plumtree-style self-repairing broadcast are optional future mechanisms, not
Phase-1 dependencies.
