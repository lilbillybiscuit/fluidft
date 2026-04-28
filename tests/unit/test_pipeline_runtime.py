"""Unit tests for fluidft.backend.torch.pipeline planning helpers (no torch.distributed).

The communication path (`PipelineRuntime.migrate_to`) is exercised by the
integration test on a 2-rank gloo PG; here we cover the deterministic
planning logic.
"""
from __future__ import annotations

import pytest

from fluidft.backend.torch.pipeline import (
    diff_assignments,
    plan_shrink_assignment,
    stage_index_of,
)


class TestDiffAssignments:
    def test_no_change_returns_empty(self):
        assert diff_assignments([0, 0, 1, 1], [0, 0, 1, 1]) == []

    def test_simple_drop_redistributes(self):
        # Layers 0,1 stay on rank 0; layers 2,3 move from rank 1 to rank 2
        old = [0, 0, 1, 1]
        new = [0, 0, 2, 2]
        moves = diff_assignments(old, new)
        assert moves == [(2, 1, 2), (3, 1, 2)]

    def test_two_way_swap(self):
        old = [0, 0, 1, 1, 2, 2]
        new = [0, 0, 2, 2, 1, 1]
        moves = sorted(diff_assignments(old, new))
        assert moves == [(2, 1, 2), (3, 1, 2), (4, 2, 1), (5, 2, 1)]

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            diff_assignments([0, 0, 1], [0, 0, 1, 1])


class TestStageIndexOf:
    def test_contiguous_layout(self):
        # 8 layers across ranks [0, 1, 2, 3]
        assignment = [0, 0, 1, 1, 2, 2, 3, 3]
        ranks = [0, 1, 2, 3]
        for r in ranks:
            assert stage_index_of(assignment, r, ranks) == r

    def test_reordered_owners(self):
        # If rank 5 holds the *first* layers, it's stage 0 even though its
        # rank id is highest.
        assignment = [5, 5, 1, 1, 2, 2]
        ranks = [1, 2, 5]
        assert stage_index_of(assignment, 5, ranks) == 0
        assert stage_index_of(assignment, 1, ranks) == 1
        assert stage_index_of(assignment, 2, ranks) == 2

    def test_rank_not_in_pipeline_raises(self):
        with pytest.raises(ValueError):
            stage_index_of([0, 1], 99, [0, 1])


class TestPlanShrinkAssignment:
    def test_drop_middle_rank(self):
        # 8 layers, ranks [0,1,2,3]. Drop rank 2 -> survivors [0,1,3].
        cur = [0, 0, 1, 1, 2, 2, 3, 3]
        new = plan_shrink_assignment(cur, [0, 1, 2, 3], dropped_rank=2)
        assert new == [0, 0, 0, 1, 1, 1, 3, 3]
        # Stage order preserved among survivors
        assert stage_index_of(new, 0, [0, 1, 3]) == 0
        assert stage_index_of(new, 1, [0, 1, 3]) == 1
        assert stage_index_of(new, 3, [0, 1, 3]) == 2

    def test_drop_last_rank(self):
        cur = [0, 0, 1, 1, 2, 2, 3, 3]
        new = plan_shrink_assignment(cur, [0, 1, 2, 3], dropped_rank=3)
        # 8 layers / 3 stages = 3,3,2 -> ranks 0,1,2
        assert new == [0, 0, 0, 1, 1, 1, 2, 2]

    def test_drop_with_uneven_distribution(self):
        # 10 layers across 4 ranks (3,3,2,2 originally) -> drop rank 1
        cur = [0, 0, 0, 1, 1, 1, 2, 2, 3, 3]
        new = plan_shrink_assignment(cur, [0, 1, 2, 3], dropped_rank=1)
        # 10 layers across [0, 2, 3] -> 4, 3, 3
        assert new == [0, 0, 0, 0, 2, 2, 2, 3, 3, 3]

    def test_drop_unknown_rank_raises(self):
        with pytest.raises(ValueError):
            plan_shrink_assignment([0, 0, 1, 1], [0, 1], dropped_rank=99)

    def test_cannot_shrink_to_zero(self):
        with pytest.raises(ValueError):
            plan_shrink_assignment([0, 0], [0], dropped_rank=0)

    def test_minimal_move_count_after_shrink(self):
        # Sanity: shrinking should produce an assignment whose diff vs the
        # original is small. With 8 layers / 4 ranks (2 each) -> drop rank
        # 2 -> survivors [0,1,3] with 3,3,2 layers, the diff is exactly:
        #   layer 2 (1 -> 0)   one upstream shift to fill rank 0
        #   layer 4 (2 -> 1)   layers from dropped rank go to rank 1
        #   layer 5 (2 -> 1)   ditto
        # = 3 moves, well below the 8-layer ceiling.
        cur = [0, 0, 1, 1, 2, 2, 3, 3]
        new = plan_shrink_assignment(cur, [0, 1, 2, 3], dropped_rank=2)
        moves = diff_assignments(cur, new)
        moved_layers = {layer for (layer, _, _) in moves}
        assert moved_layers == {2, 4, 5}, (
            f"unexpected move set under contiguous policy: {moved_layers}"
        )
        # No move sources the dropped rank as a destination.
        assert all(dst != 2 for (_, _, dst) in moves)
        # At least the dropped rank's layers move OFF of it.
        assert {(4, 2, 1), (5, 2, 1)}.issubset(set(moves))
