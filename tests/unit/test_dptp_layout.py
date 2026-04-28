from fluidft.control.dptp_layout import DpTpLayout


def test_single_tp_rank_loss_shrinks_only_that_dp_group():
    layout = DpTpLayout.rectangular(dp=3, tp=4).drop_rank(11)

    assert layout.tp_sizes == (4, 4, 3)
    assert layout.survivor_ranks == (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
    assert layout.group_for_rank(10).ranks == (8, 9, 10)
    assert layout.local_tp_rank(10) == 2


def test_two_rank_losses_are_framework_decisions_not_injector_decisions():
    layout = DpTpLayout.rectangular(dp=3, tp=4)
    layout = layout.drop_rank(11)
    layout = layout.drop_rank(10)

    assert layout.tp_sizes == (4, 4, 2)
    assert layout.survivor_ranks == (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
    assert layout.to_metadata()["tp_sizes"] == [4, 4, 2]
