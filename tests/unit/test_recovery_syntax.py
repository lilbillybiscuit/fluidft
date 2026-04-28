from __future__ import annotations

import fluidft.compute as flft


def test_drop_park_admit_syntax_serializes():
    rule = (
        flft.on("rank_lost")
        .at("step")
        .named("drop-park-admit")
        .choose(
            flft.drop_unit("dp", scope="local")
            .then(flft.park_spares(pool="warm"))
            .later(
                flft.admit_spares(pool="warm", mode="swap", axis="dp").when(
                    "spare_ready"
                )
            ),
            flft.swap(spare="$pool:warm").when("compatible_spare_ready"),
            flft.checkpoint_fallback(),
        )
    )

    assert rule.primary is not None
    record = rule.as_record()
    assert record["event"] == "rank_lost"
    assert record["boundary"] == "step"
    assert record["name"] == "drop-park-admit"

    first = record["choices"][0]
    assert first["op"] == "drop_unit"
    assert first["args"] == {
        "axis": "dp",
        "position": "$fault.position",
        "scope": "local",
    }
    assert first["then"][0] == {
        "op": "park_spares",
        "args": {
            "devices": "$eligible_spares",
            "pool": "warm",
            "state": "spare",
        },
    }
    assert first["later"][0] == {
        "op": "admit_spares",
        "args": {"pool": "warm", "mode": "swap", "axis": "dp"},
        "when": ["spare_ready"],
    }


def test_recovery_rule_plan_shape_fits_control_plane_payload():
    rule = flft.on("node_lost").choose(
        flft.drop_node(axis="dp").then(flft.rebuild_groups(axes=("dp", "tp"))),
    )

    assert rule.as_recovery_plan() == {
        "syntax": {
            "event": "node_lost",
            "boundary": "step",
            "choices": [
                {
                    "op": "drop_node",
                    "args": {"node": "$fault.node", "axis": "dp", "scope": "local"},
                    "then": [
                        {
                            "op": "rebuild_groups",
                            "args": {"axes": ["dp", "tp"]},
                        }
                    ],
                }
            ],
        }
    }


def test_recovery_rule_pretty_prints_policy_order():
    rule = flft.on("rank_lost").choose(
        flft.drop_unit("dp").later(flft.grow("dp", pool="warm")),
        flft.checkpoint_fallback(),
    )

    rendered = rule.pretty()
    assert "on rank_lost at step" in rendered
    assert "choice 1:" in rendered
    assert "drop_unit(axis=dp" in rendered
    assert "later grow(axis=dp" in rendered
    assert "choice 2:" in rendered
