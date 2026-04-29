# Fluid-RLC Invariants

1. No failed device appears in the active target layout.
2. No transition commits unless every critical target region has a source.
3. No rank activates a new layout before `COMMIT(epoch+1)`.
4. All active ranks agree on epoch and active layout id.
5. Process groups are created in deterministic global order.
6. Only committed checkpoints are recoverable.
7. Opaque communication is not live-recovered unless enclosed by a replay-safe boundary.
8. Rebalance weights are unit-level unless a realization declares one device equals one unit.
9. Boundary snapshots restore progress metadata, not destructive tensor migrations.
10. If the backend cannot realize a plan, the planner chooses another plan or fails closed.

## Hard warnings

- Do not rely on a PyTorch/NCCL process group that may include a failed rank for recovery coordination.
- Do not call `dist.barrier()` on a communicator that may include a failed rank.
- Do not treat requested, staged, or uploading async checkpoints as recoverable.
- Do not weight gradients per physical GPU in TP/PP layouts unless the realization declares one GPU equals one gradient-producing unit.
- Do not infer parallelism semantics from communication traces alone; registered realizations define semantics.
- Do not claim live CP/PP/EP recovery unless a backend plugin can actually execute the transition.
