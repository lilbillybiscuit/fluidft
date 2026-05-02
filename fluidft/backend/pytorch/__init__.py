"""PyTorch backend components for FluidFT."""

from fluidft.backend.pytorch.adapter import PreparedDDP, PyTorchBackendAdapter
from fluidft.backend.pytorch.dcp import DCPCheckpointManager
from fluidft.backend.pytorch.ddp_hooks import WeightedDDPState, install_weighted_hook, weighted_allreduce_hook
from fluidft.backend.pytorch.dtensor_tp import (
    attach_current_shard_map,
    build_device_mesh,
    execute_live_reshard,
    merged_shard_map,
    plan_tp_reshard,
    selected_transport,
    shard_map_from_state,
    torchcomms_available,
    validate_shard_map,
)
from fluidft.backend.pytorch.process_groups import ProcessGroupManager, ordered_group_specs
from fluidft.backend.pytorch.sampler import FluidDistributedSampler

__all__ = [
    "DCPCheckpointManager",
    "FluidDistributedSampler",
    "PreparedDDP",
    "ProcessGroupManager",
    "PyTorchBackendAdapter",
    "WeightedDDPState",
    "attach_current_shard_map",
    "build_device_mesh",
    "execute_live_reshard",
    "install_weighted_hook",
    "merged_shard_map",
    "ordered_group_specs",
    "plan_tp_reshard",
    "selected_transport",
    "shard_map_from_state",
    "torchcomms_available",
    "validate_shard_map",
    "weighted_allreduce_hook",
]
