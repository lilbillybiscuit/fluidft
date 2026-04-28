"""Unit tests for fluidft.backend.torch.ops.gather_sharded_state /
apply_sharded_state.

These are the native helpers that handle TP-shrink for tagged-param models
(raw nn.Parameter with `_fluidft_shard_axis` / `_fluidft_shard_unit` attrs,
not DTensor). The distributed collectives are stubbed with a world-size=1
PG so the math can be verified without NCCL / a multi-GPU harness.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist
import torch.nn as nn

from fluidft.backend.torch.ops import (
    apply_sharded_state,
    gather_sharded_state,
    shard_offsets,
    shard_sizes,
)


# ----------------------------------------------------------------- helpers


def _init_local_pg():
    """Init a single-process group for collective stubs (world_size=1)."""
    import os, socket
    if dist.is_initialized():
        return dist.group.WORLD
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    # unique port per test so parallel pytest workers don't collide
    s = socket.socket(); s.bind(("", 0)); port = s.getsockname()[1]; s.close()
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    dist.init_process_group(backend="gloo", rank=0, world_size=1)
    return dist.group.WORLD


@pytest.fixture(scope="module", autouse=True)
def _local_pg():
    pg = _init_local_pg()
    yield pg
    # Tear down so later tests in the same session see a clean
    # dist-uninitialized state (otherwise test_pg_cache's
    # `no_dist_returns_zero` fails).
    try:
        if dist.is_initialized():
            dist.destroy_process_group()
    except Exception:
        pass


class TaggedLinear(nn.Module):
    """Minimal tagged-param module: two sharded weights + one replicated bias.

    Shard axis 0 is column-parallel (like Qwen's q_proj), axis 1 is
    row-parallel (like Qwen's o_proj). Unit can be set to test head-aligned
    sharding.
    """

    def __init__(self, hidden: int, local_out: int, local_in: int, *, unit: int = 1):
        super().__init__()
        self.w_col = nn.Parameter(torch.randn(local_out, hidden))
        self.w_col._fluidft_shard_axis = 0
        self.w_col._fluidft_shard_unit = unit
        self.w_row = nn.Parameter(torch.randn(hidden, local_in))
        self.w_row._fluidft_shard_axis = 1
        self.w_row._fluidft_shard_unit = unit
        self.bias = nn.Parameter(torch.zeros(hidden))  # replicated, no tag


# ----------------------------------------------------------- shard math


def test_shard_sizes_even():
    assert shard_sizes(12, 3) == [4, 4, 4]


def test_shard_sizes_uneven_first_gets_extra():
    assert shard_sizes(10, 3) == [4, 3, 3]


def test_shard_sizes_head_aligned():
    # 28 heads * 128 head_dim = 3584, split to 3 -> head counts [10, 9, 9]
    # -> widths [1280, 1152, 1152].
    assert shard_sizes(3584, 3, unit=128) == [1280, 1152, 1152]


def test_shard_sizes_rejects_non_multiple_of_unit():
    with pytest.raises(ValueError):
        shard_sizes(10, 3, unit=3)


def test_shard_offsets_prefix_sum():
    assert shard_offsets([4, 4, 4]) == [0, 4, 8]
    assert shard_offsets([4, 3, 3]) == [0, 4, 7]


# ------------------------------------ gather -> apply roundtrip (world=1)


def _build_full_world_1(hidden, total_out, total_in, unit=1):
    """Build a module sized as if a single rank held the full tensor
    (tp=1), so gather() is a no-op and apply() just slices."""
    return TaggedLinear(hidden, total_out, total_in, unit=unit)


def test_gather_replicates_without_tag(_local_pg):
    # Replicated params (no _fluidft_shard_axis) should pass through unchanged.
    m = nn.Linear(8, 4)
    # no tag -> should be "rep" in the gathered state
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    staged = gather_sharded_state(model=m, optimizer=opt, tp_pg=_local_pg)
    assert len(staged) == 2  # weight + bias
    assert all(e["kind"] == "rep" for e in staged)
    # W should equal original
    for e, p in zip(staged, m.parameters()):
        assert torch.allclose(e["W"], p.detach().cpu())


def test_gather_tags_shd_for_tagged_params(_local_pg):
    m = TaggedLinear(hidden=8, local_out=6, local_in=6)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    staged = gather_sharded_state(model=m, optimizer=opt, tp_pg=_local_pg)
    assert [e["kind"] for e in staged] == ["shd", "shd", "rep"]
    # Sharded entries record their axis/unit from the param.
    assert staged[0]["axis"] == 0
    assert staged[1]["axis"] == 1


def test_roundtrip_world1_no_shrink(_local_pg):
    """world=1 gather then tp=1 apply should be an identity."""
    torch.manual_seed(0)
    m_old = TaggedLinear(hidden=8, local_out=6, local_in=6)
    opt_old = torch.optim.AdamW(m_old.parameters(), lr=1e-3)

    # Take one AdamW step so exp_avg / exp_avg_sq are populated.
    loss = (m_old.w_col.sum() + m_old.w_row.sum() + m_old.bias.sum())
    loss.backward()
    opt_old.step()

    staged = gather_sharded_state(model=m_old, optimizer=opt_old,
                                  tp_pg=_local_pg)

    m_new = TaggedLinear(hidden=8, local_out=6, local_in=6)   # tp=1 again
    opt_new = torch.optim.AdamW(m_new.parameters(), lr=1e-3)
    stats = apply_sharded_state(model=m_new, optimizer=opt_new, staged=staged,
                                new_tp_size=1, new_tp_rank=0)
    assert stats["num_sharded"] == 2
    assert stats["num_replicated"] == 1

    # Params copied verbatim
    assert torch.allclose(m_new.w_col, m_old.w_col)
    assert torch.allclose(m_new.w_row, m_old.w_row)
    assert torch.allclose(m_new.bias, m_old.bias)
    # Optimizer state copied
    old_m = opt_old.state[m_old.w_col]["exp_avg"]
    new_m = opt_new.state[m_new.w_col]["exp_avg"]
    assert torch.allclose(old_m, new_m)


def test_shrink_tp4_to_tp3_col_parallel(_local_pg):
    """Gather at tp=1 (the "full" view), then apply at tp=3 to get the
    survivor-0 slice. Math test: survivor-0 should receive the first
    ceil(full/3)-unit rows.
    """
    torch.manual_seed(1)
    full_out = 12
    # Simulate a freshly-built stage holding the full tensor (tp=1).
    m_full = TaggedLinear(hidden=4, local_out=full_out, local_in=full_out)
    opt_full = torch.optim.AdamW(m_full.parameters(), lr=1e-3)
    (m_full.w_col.sum() + m_full.w_row.sum() + m_full.bias.sum()).backward()
    opt_full.step()

    staged = gather_sharded_state(model=m_full, optimizer=opt_full,
                                  tp_pg=_local_pg)

    # Now rebuild at tp=3 rank=0, which should get rows [0:4] of w_col
    # and cols [0:4] of w_row.
    sizes = shard_sizes(full_out, 3)  # [4, 4, 4]
    offs = shard_offsets(sizes)
    m_new = TaggedLinear(hidden=4, local_out=sizes[0], local_in=sizes[0])
    opt_new = torch.optim.AdamW(m_new.parameters(), lr=1e-3)
    apply_sharded_state(model=m_new, optimizer=opt_new, staged=staged,
                        new_tp_size=3, new_tp_rank=0)

    assert torch.allclose(m_new.w_col, m_full.w_col[offs[0]:offs[0]+sizes[0]])
    assert torch.allclose(m_new.w_row, m_full.w_row[:, offs[0]:offs[0]+sizes[0]])
    assert torch.allclose(m_new.bias, m_full.bias)   # replicated
    # Optimizer state sliced correctly
    old_ex = opt_full.state[m_full.w_col]["exp_avg"]
    new_ex = opt_new.state[m_new.w_col]["exp_avg"]
    assert torch.allclose(new_ex, old_ex[offs[0]:offs[0]+sizes[0]])


def test_shrink_tp4_to_tp3_rank1(_local_pg):
    """Same shrink, rank=1: should get the middle slice."""
    torch.manual_seed(2)
    full_out = 15  # 15/3 = [5, 5, 5]
    m_full = TaggedLinear(hidden=6, local_out=full_out, local_in=full_out)
    opt_full = torch.optim.AdamW(m_full.parameters(), lr=1e-3)
    (m_full.w_col.sum() + m_full.w_row.sum() + m_full.bias.sum()).backward()
    opt_full.step()

    staged = gather_sharded_state(model=m_full, optimizer=opt_full,
                                  tp_pg=_local_pg)
    sizes = shard_sizes(full_out, 3)
    offs = shard_offsets(sizes)
    m_new = TaggedLinear(hidden=6, local_out=sizes[1], local_in=sizes[1])
    opt_new = torch.optim.AdamW(m_new.parameters(), lr=1e-3)
    apply_sharded_state(model=m_new, optimizer=opt_new, staged=staged,
                        new_tp_size=3, new_tp_rank=1)

    assert torch.allclose(m_new.w_col,
                          m_full.w_col[offs[1]:offs[1]+sizes[1]])
    assert torch.allclose(m_new.w_row,
                          m_full.w_row[:, offs[1]:offs[1]+sizes[1]])


def test_head_aligned_shrink(_local_pg):
    """With unit=head_dim, shrink respects head boundaries even for uneven
    head counts (e.g. 10 heads * 4 dim = 40, shrink to 3 -> [4,3,3] heads
    -> widths [16, 12, 12])."""
    torch.manual_seed(3)
    head_dim = 4
    n_heads = 10
    total = n_heads * head_dim  # 40
    m_full = TaggedLinear(hidden=6, local_out=total, local_in=total,
                          unit=head_dim)
    opt_full = torch.optim.AdamW(m_full.parameters(), lr=1e-3)
    (m_full.w_col.sum() + m_full.w_row.sum() + m_full.bias.sum()).backward()
    opt_full.step()

    staged = gather_sharded_state(model=m_full, optimizer=opt_full,
                                  tp_pg=_local_pg)
    sizes = shard_sizes(total, 3, unit=head_dim)
    assert sizes == [16, 12, 12]
    offs = shard_offsets(sizes)

    for rank_i in range(3):
        m_new = TaggedLinear(hidden=6, local_out=sizes[rank_i],
                             local_in=sizes[rank_i], unit=head_dim)
        opt_new = torch.optim.AdamW(m_new.parameters(), lr=1e-3)
        apply_sharded_state(model=m_new, optimizer=opt_new, staged=staged,
                            new_tp_size=3, new_tp_rank=rank_i)
        expected = m_full.w_col[offs[rank_i]:offs[rank_i]+sizes[rank_i]]
        assert torch.allclose(m_new.w_col, expected), f"rank {rank_i}"


def test_apply_rejects_param_count_mismatch(_local_pg):
    m_full = TaggedLinear(hidden=4, local_out=8, local_in=8)
    opt_full = torch.optim.AdamW(m_full.parameters(), lr=1e-3)
    staged = gather_sharded_state(model=m_full, optimizer=opt_full,
                                  tp_pg=_local_pg)
    # Give apply a model with different parameter count
    m_wrong = nn.Linear(4, 4)  # 2 params vs staged 3
    opt_wrong = torch.optim.AdamW(m_wrong.parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="parameter count mismatch"):
        apply_sharded_state(model=m_wrong, optimizer=opt_wrong,
                            staged=staged, new_tp_size=1, new_tp_rank=0)


def test_pre_steps_done_override(_local_pg):
    m_full = TaggedLinear(hidden=4, local_out=6, local_in=6)
    opt_full = torch.optim.AdamW(m_full.parameters(), lr=1e-3)
    (m_full.w_col.sum() + m_full.w_row.sum() + m_full.bias.sum()).backward()
    opt_full.step()
    staged = gather_sharded_state(model=m_full, optimizer=opt_full,
                                  tp_pg=_local_pg)
    m_new = TaggedLinear(hidden=4, local_out=6, local_in=6)
    opt_new = torch.optim.AdamW(m_new.parameters(), lr=1e-3)
    apply_sharded_state(model=m_new, optimizer=opt_new, staged=staged,
                        new_tp_size=1, new_tp_rank=0, pre_steps_done=42)
    for p in m_new.parameters():
        st = opt_new.state.get(p, {})
        if "step" in st:
            assert float(st["step"]) == 42.0


def test_returns_byte_counts_and_walltime(_local_pg):
    m = TaggedLinear(hidden=4, local_out=6, local_in=6)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    staged = gather_sharded_state(model=m, optimizer=opt, tp_pg=_local_pg)
    m_new = TaggedLinear(hidden=4, local_out=6, local_in=6)
    opt_new = torch.optim.AdamW(m_new.parameters(), lr=1e-3)
    stats = apply_sharded_state(model=m_new, optimizer=opt_new, staged=staged,
                                new_tp_size=1, new_tp_rank=0)
    assert stats["num_params"] == 3
    assert stats["num_sharded"] == 2
    assert stats["num_replicated"] == 1
    assert stats["bytes_written"] > 0
    assert stats["wall_s"] >= 0
