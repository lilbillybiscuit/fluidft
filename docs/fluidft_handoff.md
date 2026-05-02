# FluidFT Handoff Validation

Generated: 2026-04-30T06:30:34-04:00

## Implemented

- Core recoverability model: `LayoutState`, state regions, sources, checkpoints, process groups, shard maps, policies, certificates, and transition IR.
- Planner simulator: `fluidctl planner simulate` and `examples/bench_fault_coverage.py` cover the handoff DP/TP/PP/CP/EP scenario matrix and emit JSON/CSV artifacts.
- PyTorch v0 executable path: weighted DDP rebalancing, weighted sampler updates, DCP committed-checkpoint restore, external SIGKILL injection, and restart validation.
- Experimental PyTorch DTensor TP path: feature-gated behind `FLUIDFT_LIVE_RESHARD=1`; not selected by default and fails execution if no real DTensor objects are registered.
- Slurm validation harness: `jobs/run_qwen_1_5b_fluidft.sbatch` runs Qwen 1.5B on GSM8K parquet with external injector support and per-run summary CSV/JSON.

## Validation Artifacts

- Planner coverage: `runs/plots/planner_scenarios.json`, `runs/plots/plan_choices.csv`, `runs/plots/state_availability_rejections.csv`, `runs/plots/retained_capacity.csv`, `runs/plots/fault_coverage.md`.
- Completed Qwen recovery run: Slurm job `57874018`, `dp=2,tp=1`, A5000 x2, external `SIGKILL`, restored from committed checkpoint `step_2`, artifacts under `runs/qwen_1_5b/57874018/`.
- Pending DPxTP validation: Slurm jobs `57873270` (`a5000`, `dp=2,tp=2`) and `57873276` (`a100`, `dp=2,tp=2`) remain queued on `scavenge_gpu`.

## Known Limits

- Live arbitrary TP/PP/CP/EP reshard remains a modeled planner capability unless a backend explicitly advertises executable support.
- Qwen `dp=2,tp=2` runtime validation is still pending cluster scheduling; previous V100 attempts were blocked by an installed PyTorch build that lacks V100 kernel support.
- Coordinator plans can be reconstructed from committed checkpoints and fault events in the Qwen summary, but the live restart path is currently driven by TorchElastic plus DCP restore rather than in-process rank-command polling.
- Hetu/NTP/TorchFT integrations are represented as planner/comparison mechanisms, not live cross-framework migration.
