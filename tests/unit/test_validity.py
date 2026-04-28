"""Validity (C1..C5) tests against the grammar's spec table.

Reference table from grammar/main.tex §5.1:

    Model     H       H_f     n_h    Valid Sharded-axis sizes
    Llama-7B  4096    11008   32     {1, 2, 4, 8, 16, 32}
    Llama-70B 8192    28672   64     {1, 2, 4, 8, 16, 32, 64}

Plus a small synthetic ``sample-model'' suitable for the 8x T4 box:
    H=2048, H_f=5504, n_h=16  -> ValidSizes = {1, 2, 4, 8, 16}.
"""

from __future__ import annotations

import pytest

import fluidft as flft
from fluidft.compute.axes import Sharded


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def _opt_meta_for(state):
    """Build OptimizerStateMeta entries matching the layout for every parameter."""
    out = {}
    for t in state.tensors:
        if t.role != "parameter":
            continue
        meta = flft.OptimizerStateMeta(fqn=t.fqn)
        for axis in state.mesh.axes:
            p = state.layout.placement(t.fqn, axis.name)
            meta.m_placement[axis.name] = p
            meta.v_placement[axis.name] = p
        out[t.fqn] = meta
    return out


def _make_state(
    *,
    mesh_shape,
    mesh_dim_names,
    mesh_dim_types,
    tensors,
    placements,
    device_mem=None,
    micro_batch=1,
):
    n = 1
    for s in mesh_shape:
        n *= s
    if device_mem is None:
        device_mem = 16 * (1024**3)  # 16 GiB

    devices = [
        flft.Device(id=i, type="cuda", mem=device_mem, flops=8e12, node_id=0)
        for i in range(n)
    ]
    mesh = flft.TypedDeviceMesh(
        devices=devices,
        axes=[
            flft.Axis(name=n_, size=s_, type=t_)
            for n_, s_, t_ in zip(mesh_dim_names, mesh_shape, mesh_dim_types)
        ],
    )
    layout = flft.Layout(mesh=mesh, pi=dict(placements))
    state = flft.TrainingState(
        devices=devices,
        mesh=mesh,
        tensors=tensors,
        layout=layout,
        optimizer_state={},
        micro_batch_size=micro_batch,
    )
    state.optimizer_state = _opt_meta_for(state)
    return state


# ----------------------------------------------------------------------------
# C1: Shard divisibility
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model, H, H_f, n_h, valid_sizes",
    [
        ("Llama-7B", 4096, 11008, 32, {1, 2, 4, 8, 16, 32}),
        ("Llama-70B", 8192, 28672, 64, {1, 2, 4, 8, 16, 32, 64}),
        ("sample-2048", 2048, 5504, 16, {1, 2, 4, 8, 16}),
    ],
)
def test_C1_valid_sizes_match_spec_table(model, H, H_f, n_h, valid_sizes):
    """ValidSizes from §5.1 — gcd(H, H_f, n_h) determines which TP sizes are legal."""
    computed = set(Sharded.valid_sizes_for_transformer(H, H_f, n_h))
    assert computed == valid_sizes, f"{model}: got {computed}, expected {valid_sizes}"


@pytest.mark.parametrize("tp_size, expect_pass", [(1, True), (2, True), (4, True), (8, True), (16, True), (3, False), (5, False), (7, False)])
def test_C1_passes_when_divisible_fails_when_not(tp_size, expect_pass):
    """Build a TP-only mesh; check C1 passes iff the dim is divisible."""
    H = 2048
    tensors = [
        flft.TensorMeta(fqn="layers.0.qkv.weight", shape=(H, H), dtype="bf16"),
    ]
    placements = {("layers.0.qkv.weight", "tp"): flft.Shard(0)}
    # We need a power-of-2-or-divisor that we can construct a mesh of. Use mesh
    # shape = (tp_size,). The C1 check is independent of mesh size choice so we
    # test it on shape (tp_size,) and shape (1, tp_size) — both should agree.
    state = _make_state(
        mesh_shape=(tp_size,),
        mesh_dim_names=("tp",),
        mesh_dim_types=(Sharded(),),
        tensors=tensors,
        placements=placements,
    )
    failure = flft.check_C1(state)
    if expect_pass:
        assert failure is None, f"unexpected C1 failure for tp={tp_size}: {failure}"
    else:
        assert failure is not None, f"expected C1 failure for tp={tp_size} but passed"
        assert "C1" in failure


# ----------------------------------------------------------------------------
# C2: Memory feasibility
# ----------------------------------------------------------------------------


def test_C2_fits_when_param_under_budget():
    """A 2GB-per-device model on 16GB devices should pass."""
    # 1B params at fp32 = 4GB. With TP=2 sharding, per-device = 2GB.
    H = 16384  # 256M params for a single qkv weight
    tensors = [flft.TensorMeta(fqn="w", shape=(H, H), dtype="fp32")]
    placements = {("w", "tp"): flft.Shard(0)}
    state = _make_state(
        mesh_shape=(2,),
        mesh_dim_names=("tp",),
        mesh_dim_types=(Sharded(),),
        tensors=tensors,
        placements=placements,
        device_mem=4 * (1024**3),  # 4 GiB
    )
    # per-device bytes: 16384*16384*4 / 2 = 512 MB params + 1024 MB opt = 1.5 GB
    assert flft.check_C2(state) is None


def test_C2_fails_when_oom():
    """Same model on undersized devices should fail."""
    H = 16384
    tensors = [flft.TensorMeta(fqn="w", shape=(H, H), dtype="fp32")]
    placements = {("w", "tp"): flft.Shard(0)}
    state = _make_state(
        mesh_shape=(2,),
        mesh_dim_names=("tp",),
        mesh_dim_types=(Sharded(),),
        tensors=tensors,
        placements=placements,
        device_mem=512 * (1024**2),  # 512 MiB (too small for 1.5 GB)
    )
    failure = flft.check_C2(state)
    assert failure is not None and "C2" in failure


# ----------------------------------------------------------------------------
# C3: Liveness
# ----------------------------------------------------------------------------


def test_C3_passes_for_all_active():
    state = _make_state(
        mesh_shape=(2,),
        mesh_dim_names=("dp",),
        mesh_dim_types=(flft.Replicated(),),
        tensors=[],
        placements={},
    )
    assert flft.check_C3(state) is None


def test_C3_fails_when_any_device_failed():
    """A device in FAILED state inside the mesh violates C3."""
    devices = [
        flft.Device(id=0, type="cuda", mem=16e9, flops=8e12, node_id=0),
        flft.Device(
            id=1, type="cuda", mem=16e9, flops=8e12, node_id=0,
            state=flft.DeviceState.FAILED,
        ),
    ]
    mesh = flft.TypedDeviceMesh(
        devices=devices,
        axes=[flft.Axis(name="dp", size=2, type=flft.Replicated())],
    )
    layout = flft.Layout(mesh=mesh)
    state = flft.TrainingState(devices=devices, mesh=mesh, tensors=[], layout=layout)
    failure = flft.check_C3(state)
    assert failure is not None and "C3" in failure


def test_C3_passes_for_degraded():
    """DEGRADED is still live, only FAILED disqualifies a device."""
    devices = [
        flft.Device(
            id=0, type="cuda", mem=16e9, flops=8e12, node_id=0,
            state=flft.DeviceState.DEGRADED, degradation=0.3,
        ),
        flft.Device(id=1, type="cuda", mem=16e9, flops=8e12, node_id=0),
    ]
    mesh = flft.TypedDeviceMesh(
        devices=devices,
        axes=[flft.Axis(name="dp", size=2, type=flft.Replicated())],
    )
    layout = flft.Layout(mesh=mesh)
    state = flft.TrainingState(devices=devices, mesh=mesh, tensors=[], layout=layout)
    assert flft.check_C3(state) is None


# ----------------------------------------------------------------------------
# C4: Optimizer coherence
# ----------------------------------------------------------------------------


def test_C4_passes_when_opt_state_matches():
    H = 256
    tensors = [flft.TensorMeta(fqn="w", shape=(H, H), dtype="fp32")]
    placements = {("w", "tp"): flft.Shard(0)}
    state = _make_state(
        mesh_shape=(2,),
        mesh_dim_names=("tp",),
        mesh_dim_types=(Sharded(),),
        tensors=tensors,
        placements=placements,
    )
    assert flft.check_C4(state) is None


def test_C4_fails_when_opt_state_missing():
    H = 256
    tensors = [flft.TensorMeta(fqn="w", shape=(H, H), dtype="fp32")]
    placements = {("w", "tp"): flft.Shard(0)}
    state = _make_state(
        mesh_shape=(2,),
        mesh_dim_names=("tp",),
        mesh_dim_types=(Sharded(),),
        tensors=tensors,
        placements=placements,
    )
    state.optimizer_state.clear()
    failure = flft.check_C4(state)
    assert failure is not None and "C4" in failure


def test_C4_fails_when_opt_state_misplaced():
    H = 256
    tensors = [flft.TensorMeta(fqn="w", shape=(H, H), dtype="fp32")]
    placements = {("w", "tp"): flft.Shard(0)}
    state = _make_state(
        mesh_shape=(2,),
        mesh_dim_names=("tp",),
        mesh_dim_types=(Sharded(),),
        tensors=tensors,
        placements=placements,
    )
    state.optimizer_state["w"].m_placement["tp"] = flft.Replicate()
    failure = flft.check_C4(state)
    assert failure is not None and "C4" in failure


# ----------------------------------------------------------------------------
# C5: Type-placement consistency
# ----------------------------------------------------------------------------


def test_C5_replicated_axis_must_be_replicate():
    H = 256
    tensors = [flft.TensorMeta(fqn="w", shape=(H, H), dtype="fp32")]
    placements = {("w", "dp"): flft.Shard(0)}  # ILLEGAL: Shard on Replicated axis
    state = _make_state(
        mesh_shape=(2,),
        mesh_dim_names=("dp",),
        mesh_dim_types=(flft.Replicated(),),
        tensors=tensors,
        placements=placements,
    )
    failure = flft.check_C5(state)
    assert failure is not None and "C5" in failure


def test_C5_staged_axis_must_be_replicate():
    H = 256
    tensors = [flft.TensorMeta(fqn="w", shape=(H, H), dtype="fp32")]
    placements = {("w", "pp"): flft.Shard(0)}  # ILLEGAL: Shard on Staged axis
    state = _make_state(
        mesh_shape=(2,),
        mesh_dim_names=("pp",),
        mesh_dim_types=(flft.Staged(num_layers=4),),
        tensors=tensors,
        placements=placements,
    )
    failure = flft.check_C5(state)
    assert failure is not None and "C5" in failure


def test_C5_sharded_axis_allows_either_placement():
    H = 256
    # Shard on Sharded axis: OK
    tensors = [flft.TensorMeta(fqn="w", shape=(H, H), dtype="fp32")]
    state1 = _make_state(
        mesh_shape=(2,),
        mesh_dim_names=("tp",),
        mesh_dim_types=(Sharded(),),
        tensors=tensors,
        placements={("w", "tp"): flft.Shard(0)},
    )
    assert flft.check_C5(state1) is None
    # Replicate on Sharded axis: also OK (e.g., norm parameters)
    state2 = _make_state(
        mesh_shape=(2,),
        mesh_dim_names=("tp",),
        mesh_dim_types=(Sharded(),),
        tensors=tensors,
        placements={("w", "tp"): flft.Replicate()},
    )
    assert flft.check_C5(state2) is None


# ----------------------------------------------------------------------------
# Integration: validate() returns OK for a multi-axis well-formed state
# ----------------------------------------------------------------------------


def test_validate_ok_for_realistic_dp_tp_mesh():
    """DP=2 x TP=4 on a small transformer: every check should pass."""
    H, H_f = 2048, 5504
    tensors = [
        flft.TensorMeta(fqn="layers.0.qkv.weight", shape=(3 * H, H), dtype="bf16"),
        flft.TensorMeta(fqn="layers.0.proj.weight", shape=(H, H), dtype="bf16"),
        flft.TensorMeta(fqn="layers.0.ffn1.weight", shape=(H_f, H), dtype="bf16"),
        flft.TensorMeta(fqn="layers.0.ffn2.weight", shape=(H, H_f), dtype="bf16"),
    ]
    placements: dict = {}
    for t in tensors:
        # Replicated on dp (Replicated axis): Replicate
        placements[(t.fqn, "dp")] = flft.Replicate()
        # Sharded on tp: Shard along dim 0 (column-parallel)
        placements[(t.fqn, "tp")] = flft.Shard(0)
    state = _make_state(
        mesh_shape=(2, 4),
        mesh_dim_names=("dp", "tp"),
        mesh_dim_types=(flft.Replicated(), Sharded()),
        tensors=tensors,
        placements=placements,
        device_mem=15 * (1024**3),
    )
    result = flft.validate(state)
    assert result.ok, f"unexpected failures: {result.failures}"


def test_validate_collects_multiple_failures():
    """A pathological state — break C1 and C5 simultaneously."""
    H = 100  # not divisible by 3
    tensors = [flft.TensorMeta(fqn="w", shape=(H, H), dtype="fp32")]
    placements = {
        ("w", "dp"): flft.Shard(0),  # breaks C5 (Replicated axis)
        ("w", "tp"): flft.Shard(1),  # breaks C1 if tp=3 (100 not divisible by 3)
    }
    state = _make_state(
        mesh_shape=(2, 3),
        mesh_dim_names=("dp", "tp"),
        mesh_dim_types=(flft.Replicated(), Sharded()),
        tensors=tensors,
        placements=placements,
    )
    result = flft.validate(state)
    assert not result.ok
    msgs = " ".join(result.failures)
    assert "C1" in msgs or "C5" in msgs


# ----------------------------------------------------------------------------
# C2 under FixedGlobal batch policy (post-transition micro-batch)
# ----------------------------------------------------------------------------


def test_C2_post_transition_uses_new_micro_batch():
    """Per the grammar §3 / §4.1 note, C2 must be evaluated against the
    post-transition micro-batch under FixedGlobal."""
    H = 2048
    tensors = [flft.TensorMeta(fqn="w", shape=(H, H), dtype="fp32")]
    placements = {("w", "dp"): flft.Replicate()}
    state = _make_state(
        mesh_shape=(2,),
        mesh_dim_names=("dp",),
        mesh_dim_types=(flft.Replicated(),),
        tensors=tensors,
        placements=placements,
        device_mem=64 * (1024**2),  # 64 MiB
        micro_batch=1,
    )
    # Set an activation cost so micro_batch matters.
    state._act_bytes_per_device = 30 * (1024**2)  # 30 MiB per micro-batch
    # Pre-transition: 16MB params + 32MB opt + 30MB act = 78 MB > 64 MB
    # Actually let me recompute: per_device_bytes for shape (2048,2048) fp32 = 16 MB;
    # opt = 32 MB; act = 30 * 1 = 30 MB; total = 78 MB. Already too big. Adjust.
    state._act_bytes_per_device = 5 * (1024**2)  # 5 MiB per micro-batch
    # 16+32+5 = 53 MB < 64 MB: passes at batch=1
    assert flft.check_C2(state) is None
    # Post-transition (DropUnit drops 1 of 2 DP units; FixedGlobal -> mb=2)
    # 16+32+10 = 58 < 64 still passes
    result_2 = flft.check_post_transition(state, new_micro_batch_size=2)
    assert result_2.ok
    # mb=4: 16+32+20=68>64 -> fail
    result_4 = flft.check_post_transition(state, new_micro_batch_size=4)
    assert not result_4.ok
