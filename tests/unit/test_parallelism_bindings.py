from __future__ import annotations

import pytest

import fluidft as flft
from _state_helpers import make_state, small_param


def test_parallelism_spec_distinguishes_axis_name_from_runtime_binding():
    state = make_state(
        mesh_shape=(2, 4, 2, 2),
        mesh_dim_names=("dp", "tp", "pp", "cp"),
        mesh_dim_types=(
            flft.Replicated(),
            flft.Sharded(),
            flft.Staged(num_layers=8),
            flft.Sharded(),
        ),
        tensors=[small_param("w", shape=(16, 16))],
    )

    spec = (
        flft.parallelism("dp", "tp", "pp", "cp")
        .bind(flft.data_parallel("dp"))
        .bind(flft.tensor_parallel("tp", implementation="megatron_tp"))
        .bind(flft.pipeline_parallel("pp", schedule="1f1b"))
        .bind(flft.context_parallel("cp", implementation="ring_attention"))
    )

    assert spec.validate_against_mesh(state.mesh) == []
    assert spec.require("pp", "pipeline").metadata["state_source"] == "dp_peer"
    assert spec.require("cp", "context").applies_to == (
        "sequence_buffers",
        "kv_cache",
        "attention_schedule",
    )


def test_parallelism_spec_rejects_implicit_or_wrong_order_bindings():
    state = make_state(
        mesh_shape=(2, 2),
        mesh_dim_names=("dp", "pp"),
        mesh_dim_types=(flft.Replicated(), flft.Staged(num_layers=4)),
        tensors=[small_param("w", shape=(16, 16))],
    )

    spec = flft.parallelism("pp", "dp").bind(flft.pipeline_parallel("pp"))
    assert spec.validate_against_mesh(state.mesh) == [
        "natural_order ('pp', 'dp') must match mesh axes ('dp', 'pp')"
    ]

    with pytest.raises(ValueError, match="not bound"):
        spec.require("dp", "data")


def test_custom_parallel_binding_models_nonstandard_worker_groups():
    spec = flft.parallelism("D", "T", "C").bind(
        flft.custom_parallel(
            "C",
            role="context",
            implementation="verl_sequence_worker_group",
            applies_to=("tokens", "attention_mask"),
            state_policy="repartition_buffers",
            natural_order="not_assumed_by_backend",
        )
    )

    record = spec.as_record()
    assert record["bindings"][0]["axis"] == "C"
    assert record["bindings"][0]["implementation"] == "verl_sequence_worker_group"
    assert record["bindings"][0]["metadata"]["natural_order"] == "not_assumed_by_backend"
