# Declarative Fault Tolerance Designs

These designs separate three concepts that are easy to conflate:

- **Axis name**: a coordinate in a product space, for example `("dp", "tp", "pp", "cp")`.
- **Axis type**: algebraic constraints, for example `Replicated`, `Sharded`, `Staged`.
- **Axis binding**: real runtime semantics, for example PyTorch DDP, DTensor TP,
  torch pipeline, Megatron TP, ring/context parallelism, or a custom worker
  group.

Naming an axis `pp` is not enough to apply pipeline parallelism.  A production
runtime must bind that axis to a pipeline implementation, a schedule, and a
stage-state source.

## Design A: Session API

Best for research code and Qwen-style fine-tuning where the training loop is
still normal Python.

```python
mesh = flft.init_typed_mesh(
    "cuda",
    mesh_shape=(2, 4, 2, 2),
    mesh_dim_names=("dp", "tp", "pp", "cp"),
    mesh_dim_types=(
        flft.Replicated(),
        flft.Sharded(),
        flft.Staged(num_layers=32),
        flft.Sharded(),
    ),
)

parallel = (
    flft.parallelism("dp", "tp", "pp", "cp")
    .bind(flft.data_parallel("dp"))
    .bind(flft.tensor_parallel("tp", implementation="megatron_tp"))
    .bind(flft.pipeline_parallel("pp", schedule="1f1b", state_source="dp_peer"))
    .bind(flft.context_parallel("cp", implementation="ring_attention"))
)

recovery = (
    flft.on("rank_lost")
    .at("optimizer_step")
    .choose(
        # If the failed rank is inside a DP replica, drop the whole replica.
        flft.drop_unit("dp", scope="local")
        .then(flft.rebuild_groups(axes=("dp", "tp", "pp", "cp")))
        .later(flft.admit_spares(pool="warm", mode="swap", axis="dp")),

        # If no DP redundancy is available, recover the PP stage exactly.
        flft.drain_pipeline(boundary="optimizer_step")
        .then(flft.repartition_stage("pp", state_source="dp_peer"))
        .then(flft.rebuild_schedule(axis="pp")),

        flft.checkpoint_fallback(),
    )
)

with flft.Session(
    state=state,
    backend=backend,
    parallelism=parallel,
    recovery=recovery,
) as sess:
    for batch in loader:
        with sess.boundary("optimizer_step"):
            loss = model(**batch).loss
            sess.backward(loss)
            sess.step()
```

Production requirements:

- Every recovery commits only at a named boundary.
- Pipeline failures abort in-flight microbatches and replay at most one
  optimizer step.
- Stage state comes from `dp_peer`, `checkpoint`, `replicated_stage_cache`, or
  `spare`; the source is explicit.
- Axis bindings validate that runtime code exists for each semantic axis.

## Design B: Config/Launcher API

Best for Slurm and benchmarks.  The Python training code stays nearly unchanged;
the launcher starts the coordinator, sidecars, trainer ranks, and external
fault injector.

```yaml
mesh:
  order: [dp, tp, pp, cp]
  sizes: {dp: auto, tp: 4, pp: 2, cp: 2}
  types: {dp: replicated, tp: sharded, pp: staged, cp: sharded}

parallelism:
  dp: {role: data, implementation: torch_ddp}
  tp: {role: tensor, implementation: megatron_tp}
  pp: {role: pipeline, implementation: torch_pipeline, schedule: 1f1b, state_source: dp_peer}
  cp: {role: context, implementation: ring_attention, sequence_dim: 1}

recovery:
  boundary: optimizer_step
  rank_lost:
    choose:
      - drop_unit: {axis: dp, scope: local}
        then:
          - rebuild_groups: [dp, tp, pp, cp]
        later:
          - admit_spares: {pool: warm, mode: swap, axis: dp}
      - drain_pipeline: {boundary: optimizer_step}
        then:
          - repartition_stage: {axis: pp, state_source: dp_peer}
          - rebuild_schedule: {axis: pp}
      - checkpoint_fallback: {}
```

Production requirements:

- Sidecars inject faults externally and never choose the transition.
- Trainers propose recovery with a serialized syntax payload.
- Coordinator commits exactly one proposal per membership epoch.
- Artifacts record the policy alternatives and the chosen transition.

## Design C: Runtime-Builder API

Best for framework integration work, especially PyTorch/JAX forks.

```python
runtime = (
    flft.RuntimeBuilder()
    .mesh(mesh)
    .parallelism(parallel)
    .state(model=model, optimizer=optimizer, scheduler=scheduler, rng=True)
    .bind("tp", torch_dtensor_adapter)
    .bind("pp", torch_pipeline_adapter)
    .bind("cp", ring_attention_adapter)
    .recovery(recovery)
    .build()
)
```

Production requirements:

- Adapters own lowering, not the planner.
- Compiled artifacts are keyed by membership epoch and layout epoch.
- Runtime adapters advertise capabilities: `can_abort_collective`,
  `can_restore_stage_from_dp_peer`, `can_repartition_context_buffers`,
  `can_rebuild_schedule`.

## Pipeline Failure Semantics

A PP rank owns unique layers.  Correct recovery must preserve or reconstruct
that state:

1. Abort the current pipeline window.
2. Roll back to the last optimizer-step boundary.
3. Choose a valid transition.
4. Restore/repartition layers and optimizer state.
5. Rebuild process groups and the pipeline schedule.
6. Replay the lost step.

FluidFT now has a framework-neutral `RepartitionStage` transition for the PP
case where the failed PP position must be removed exactly.  This fixes the
unsafe generic `Shrink(pp)` behavior for middle-stage failures.

The preferred Qwen 7B policy is:

- If `dp > 1`, drop the affected DP replica first.  This is simplest and
  preserves correctness because other replicas still own the full model.
- If no DP redundancy exists but a DP peer or checkpoint source can restore the
  failed stage, use `RepartitionStage(pp)`.
- If a compatible warm spare is ready, use `Swap` plus `restore_stage`.
- Otherwise fall back to checkpoint restart.

## Product-Space Grammar

Let a worker coordinate be a tuple:

```text
w = (d, t, p, c) in D x T x P x C
```

The natural order is the declared axis order.  Runtime systems such as Verl,
Megatron, PyTorch DTensor, or custom worker groups may store workers in a
different physical order, but FluidFT should treat that as a binding-specific
layout function:

```text
physical_rank = lower_binding(axis_bindings, coordinate)
```

This keeps the algebra closed:

- A transition maps one product-space placement to another product-space
  placement.
- Axis bindings lower placements into framework process groups.
- Custom structures fit by providing a binding with an implementation name,
  owned state kinds, and lowering hooks.

That separation is the declarative framework: users declare product axes,
runtime bindings, and recovery policy; FluidFT chooses and commits transitions;
backends execute the concrete collective/schedule/state movement.
