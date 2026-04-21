"""Reference implementations of competing fault-tolerance strategies.

These are *strategy* classes that share the same training loop in
`examples/recovery_bench.py`, so we can directly compare:

  - `CkptRestart`     : NVRx-style. Checkpoint every K steps; on any rank
                        failure, abort the whole world, rebuild from the
                        last checkpoint. Recovery cost = (rebuild cold-start
                        time) + (steps lost since last ckpt).
  - `TorchFTDrop`     : TorchFT-style. On a DP-rank failure, drop the failed
                        rank and continue with smaller world size. Optimizer
                        state on survivors is preserved, but no support for
                        TP/PP failures.
  - `FluidftPlanned`  : fluidft. Planner picks the cheapest valid transition
                        (DropUnit / Shrink / Rebalance / ...) according to
                        the grammar. Optimizer state is migrated per the
                        MigrateOpt rules from §5.

All three implement the same protocol so the bench script can swap them.
"""
from fluidft.baselines.strategies import (
    BaselineResult,
    CkptRestart,
    FluidftPlanned,
    RecoveryStrategy,
    TorchFTDrop,
)

__all__ = [
    "BaselineResult",
    "CkptRestart",
    "FluidftPlanned",
    "RecoveryStrategy",
    "TorchFTDrop",
]
