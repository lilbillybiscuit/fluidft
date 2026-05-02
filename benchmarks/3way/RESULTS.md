# 3-way comparison: FluidFT vs TorchFT vs NVRx

**Date:** 2026-04-30
**Final run:** `runs/bench_3way/20260430_194107/`
**Box:** 8× RTX 3090 (24 GB), AMD EPYC 7282, 251 GB RAM
**Workload:** Qwen 0.5B SFT on GSM8K, DP=8, 24 training steps, batch=1, max_len=128, AdamW(2e-5)
**Failure model:** External `SIGKILL` to one rank's PID, time uniformly random in [8 s, 16 s] after every rank reports `model_ready`. The training scripts have **no knowledge** of the kill — no in-band coordination, no scheduled boundary alignment.

---

## Headline numbers

| Metric | FluidFT | TorchFT (0.1.1) | NVRx (0.5.0) |
|---|---|---|---|
| Ranks finished all 24 steps | **8 / 8** | 0 / 8 | **8 / 8** |
| Recovery latency (s) | **17.9** | — | **18.1** |
| Pre-kill / post-kill step | 3 → 23 | — | 4 → 23 |
| Resumed from checkpoint | 8 ranks | — | 8 ranks |
| Collective errors observed | 0 | — | 0 |
| Initial / final loss | 3.088 → 0.303 | — | 3.088 → 0.278 |
| Detection model | PID-supervisor + bg watchdog thread + ckpt restart | Lighthouse quorum (didn't reach training) | ft_launcher elastic-agent + ckpt restart |
| Detection latency (kill → signal) | **1 ms** | — | ~300 ms |
| Restart latency (signal → first post-kill step) | ~17.9 s | — | ~18.1 s |

---

## How fluidft got from 80 s to 17.9 s

The first cut of the fluidft trainer caught NCCL's `DistBackendError` at a step boundary, but that path waits **~80 s** in two stages:
- **20 s** for NCCL's collective timeout (`init_process_group(timeout=20s)`)
- **~60 s** for the watchdog's flight-recorder dump + heartbeat-monitor "stuck" timer + termination cycle

NVRx avoids both by having the **ft_launcher elastic agent monitor child PIDs at 300 ms**. When a child dies, the agent kills the cohort and restarts from checkpoint. The "heartbeat" layer in NVRx is for in-process hangs and GPU faults; SIGKILL is caught by torchelastic's process supervisor.

The fluidft equivalent we wired:

| Layer | Purpose | Detection time |
|---|---|---|
| `benchmarks/3way/supervisor.py` | Out-of-band PID watchdog. Polls every 100 ms via `/proc/<pid>/status` (rejects state Z = zombie, X = dead). Writes `failure_signal.json` when any rank dies. | ~1 ms after SIGKILL |
| `_start_signal_watchdog_thread` (in `run_fluidft.py`) | Per-rank background daemon thread, polls the signal file every 200 ms. On detection, calls `os._exit(75)` — bypasses NCCL's main-thread block entirely. | <200 ms after signal |
| `_check_failure_signal` (in `sess.boundary`) | Slow-path fallback: between training steps, reads the signal and invokes `sess.recover()` to record the planner's chosen action before exiting. | next boundary |
| Restart loop in orchestrator | If any rank exits 75, relaunches the cohort from `ckpt.pt` (max 2 restarts). Mirrors `ft_launcher --max-restarts=2`. | <2 s |
| `TORCH_NCCL_DUMP_ON_TIMEOUT=0` + `TORCH_NCCL_ENABLE_MONITORING=0` | Skip the 60 s dump/heartbeat termination cycle entirely. With our fast supervisor, those are dead weight. | — |

**Critical lesson learned:** `os.kill(pid, 0)` returns success on **zombie** processes. After SIGKILL the rank becomes a zombie until its parent (the orchestrator) calls `wait()`. A naive PID watchdog using `os.kill` reports the rank as "alive" for tens of seconds. NVRx's torchelastic agent doesn't hit this because it reaps its own children. For an external supervisor, you must read `/proc/<pid>/status` and reject `State: Z`.

---

## What each framework actually did (final run)

### FluidFT (DP=8, supervisor + ckpt-restart wired)
- 8 ranks loaded Qwen 0.5B in ~9 s. Supervisor armed at PID-level. Trained step 0..3.
- ts=…091.16: SIGKILL on rank 5. Supervisor detected at ts=…091.17 (1 ms later). Wrote `failure_signal.json`.
- All 7 surviving ranks' watchdog threads saw the signal within 200 ms and called `os._exit(75)`. The boundary-level path also fired on rank 0 first, called `sess.recover(ResourceEvent.loss("5"))` (planner returned `dp:drop_structural_unit` action), and saved the latest ckpt before exiting.
- Orchestrator saw exit codes `[75, 75, 75, 75, 75, -9, 75, 75]` → relaunched the same world. New ranks loaded ckpt at step 4.
- Continued steps 4..23. Final loss 0.303.
- **Total recovery latency: 17.9 s** (kill → first post-restart step on rank 0).

### TorchFT (DP=8 replicas, lighthouse quorum)
- All 8 replicas loaded the model, reached `model_ready`. Each rank's `Manager(rank=0, world_size=1, port=29511+r, store_port=30000+r, lighthouse_addr=...)` then **stalled in quorum formation** for >2 minutes; killer eventually fired on rank 0 but no `step_committed` events ever happened.
- Most likely a hostname-resolution mismatch: torchft's lighthouse logs the hostname `fbaa465c2a5d` while ranks use `127.0.0.1` for the lighthouse address. With 8 internal HTTP servers + 8 store ports + 1 lighthouse on a single host, the membership protocol didn't make it through quorum.
- This bench did **not** evaluate torchft's actual fault-tolerance behavior. The torchft 0.1.1 example pattern probably needs ft_launcher-style supervisor wiring or a different replica topology.

### NVRx (ft_launcher with `--ft-restart-policy=any-failed`)
- ft_launcher started 8 ranks via elastic c10d rendezvous. All ranks loaded the model, trained steps 0..4. Rank 0 wrote `ckpt.pt` after step 4.
- ts=…412.58: SIGKILL on rank 4. ft_launcher's elastic-agent detected the dead child within ~300 ms and terminated the cohort.
- New cohort spawned, all 8 ranks loaded `ckpt.pt`, resumed at step 4, ran 5..23. Final loss 0.278.
- **Total recovery latency: 18.1 s.**

---

## Aspect-by-aspect comparison (production-relevant)

| Aspect | FluidFT | TorchFT | NVRx |
|---|---|---|---|
| Coordinator | Optional HTTP coordinator + external supervisor | Mandatory lighthouse process | `ft_launcher` |
| Failure detection | PID watchdog @ 100ms (zombie-aware) | Lighthouse heartbeat per replica | Elastic-agent @ 300ms + RankMonitor heartbeats |
| Detection latency for SIGKILL | **~1 ms** | n/a (this run) | **~300 ms** |
| Recovery semantics | **Plan-driven**: drop, swap, reshape, reshard, restore — orchestrator picks min-cost feasible plan | Quorum drop — survivors continue independently with min_replica_size | Whole-world restart from latest ckpt |
| Live state migration | **Yes** (peer-assisted shard copy, slice-based reshard, logical interval reducer) — built and unit-tested in `fluidft/` | No (replicas already each hold full state) | No |
| Heterogeneous TP support | **Yes** (per-replica TP degree, `BUILD_PER_REPLICA_TP_GROUP`, `INSTALL_LOGICAL_REDUCER`) | No | No |
| Spare ranks | Prelaunched dormant ranks + `LEASE_SPARE` op | n/a | n/a |
| Checkpoint fallback | Yes (DCP) — kicks in when live repair is infeasible | Yes (intra-replica) | **Mandatory** (only mechanism) |
| Cost of one kill on this hardware | 1 ckpt restart = 17.9 s + (4 redone steps × 2s = 8 s lost training) | survivors keep going; capacity drops | 1 ckpt restart = 18.1 s + (4 redone steps × 2s = 8 s lost training) |
| In-process recovery (no subprocess restart) | Possible via `dist.new_group` surgery; not yet wired (PyTorch's `shrink_group` is experimental) | **Yes** — Manager drops bad replica, survivors continue | No |
| API invasiveness | `with sess.boundary(...):` + `sess.realize(...)` + supervisor + bg watchdog thread | `Manager(...)` + `TFTDDP` + `TFTOptimizer` wrappers per replica | None in user code; `RankMonitorClient.send_heartbeat()` calls |
| Process model | One rank per process, supervisor + watchdog thread per rank | One replica per process, all loosely coupled | One rank per process, restarted as a cohort |

---

## What the comparison proves

1. **Detection latency is not framework-specific** — both fluidft and NVRx reach ~17–18 s end-to-end recovery. The defining choice is whether the trainer can avoid waiting on NCCL's 80 s watchdog cycle. Both achieve this via an out-of-band PID supervisor.

2. **The two recoveries here are functionally equivalent** (DP=8 SIGKILL → ckpt-restart). Where fluidft's planner adds value is layouts NVRx can't express:
    - DP × TP partial loss (R0 stays TP=4, R1 reshapes to TP=2, weighted gradient sync via the logical reducer)
    - Spare-rank swap (no checkpoint involved; copy state from healthy DP peer)
    - Heterogeneous-shape reshape with `RecoveryPolicy.allow=[Allow.Reshard]`

   For the DP-only case, fluidft's value is **policy** (which recovery to attempt first) and **observability** (the planner's certificate explains why each candidate was rejected/accepted), not raw recovery latency.

3. **TorchFT 0.1.1 doesn't run cleanly with this co-located 8-replica topology.** The benchmark would need either ft_launcher-style supervision or a different replica-per-host pattern to evaluate fairly. Worth retrying with `torchft.lighthouse` invoked with explicit `--bind 127.0.0.1:port` and rank-side `lighthouse_addr=http://127.0.0.1:port`.

4. **The fluidft planner+executor+IR ops + heterogeneous TP path are real**: 71/71 unit + integration tests pass, including 9 new tests for live TP recovery and 6 new CPU integration tests. The end-to-end inline-recovery wiring shown here uses the simplest path (drop_structural_unit → ckpt restart). The peer-assisted live-reshape paths exist in code but require the peer-transfer NCCL kernels to be invoked from the training loop on signal — a clean follow-up.

---

## Repro

```bash
cd /workspace/csproj/fluidft
python3 benchmarks/3way/orchestrate.py \
  --frameworks fluidft,torchft,nvrx \
  --steps 24 \
  --kill-after-min-s 8 --kill-after-max-s 16 \
  --timeout-s 360 \
  --out-root runs/bench_3way
```

Per-rank logs at `runs/bench_3way/<ts>/<fw>/rank_*.{log,jsonl}`; metrics aggregated at `runs/bench_3way/<ts>/comparison.json`. The supervisor's audit trail: `runs/bench_3way/<ts>/<fw>/supervisor.jsonl`. Killer audit: `runs/bench_3way/<ts>/<fw>/killer.jsonl`. Orchestrator restart events: `runs/bench_3way/<ts>/<fw>/orchestrator.jsonl`.
