"""
fluidft.backend.sim -- CPU-only simulation backend.

The simulation backend implements every Backend operation as a pure function
on TrainingState values. It issues no collectives, allocates no framework
tensors, and uses synthetic cost estimates. Its purpose is conformance
testing: tests under tests/spec/ run against this backend to verify that
the framework-neutral specification behaves as documented, independent of
any particular framework integration.
"""

from fluidft.backend.sim.backend import SimulationBackend
from fluidft.backend.sim.pipeline import PipelineRecoverySimulator, SimulatedRecovery

__all__ = ["PipelineRecoverySimulator", "SimulatedRecovery", "SimulationBackend"]
