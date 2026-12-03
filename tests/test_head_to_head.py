import pandas as pd
import pytest

from cross_sell import db, decide, did, head_to_head, online
from cross_sell.config import SCENARIOS


@pytest.fixture(scope="module")
def rows(full):
    world, slots, _, _ = full
    con = db.connect()
    db.load_world(con, world)
    return {
        name: head_to_head.comparison_rows(con, world, slots, effect)
        for name, effect in SCENARIOS.items()
    }


def _unexposed(rows: pd.DataFrame) -> pd.DataFrame:
    return rows[rows["group"] != "exposed"]


def test_unexposed_outcomes_do_not_depend_on_the_scenario(rows):
    cols = ["hit_challenger", "hit_incumbent"]
    pd.testing.assert_frame_equal(_unexposed(rows["effect"])[cols], _unexposed(rows["null"])[cols])


def test_raw_hit_rate_prefers_the_popularity_heavy_incumbent(rows):
    result = head_to_head.compare(_unexposed(rows["null"]), "raw", n_boot=200)
    assert result.hit_incumbent > result.hit_challenger


def test_after_base_rates_the_challenger_is_more_accurate(rows):
    result = head_to_head.compare(_unexposed(rows["null"]), "adjusted", n_boot=200)
    assert result.lo > 1


def test_counting_the_registered_line_erases_the_challengers_advantage(rows):
    """Popularity lists keep recommending the line just registered, and second units of
    it are common: counting them hides the cross-sell difference."""
    result = head_to_head.compare(
        _unexposed(rows["null"]), "incl", include_registered=True, n_boot=200
    )
    assert result.lo < 1 < result.hi
    assert result.only_incumbent > 2 * result.only_challenger


def test_exposed_members_favour_the_challenger_only_when_seeing_it_matters(rows):
    def exposed(name: str) -> float:
        group = rows[name][rows[name]["group"] == "exposed"]
        return head_to_head.compare(group, name, n_boot=200).lift_ratio

    unexposed = head_to_head.compare(_unexposed(rows["null"]), "u", n_boot=200).lift_ratio
    assert exposed("effect") > 1.3 * unexposed
    assert exposed("null") == pytest.approx(unexposed, rel=0.15)


def test_primary_comparison_excludes_everyone_who_opened(rows):
    primary = head_to_head.summary(rows["null"], n_boot=50)[0]
    assert primary.n == int((~rows["null"]["opened"]).sum())


@pytest.mark.parametrize("scenario", ["effect", "null"])
def test_decision_keeps_the_challenger_in_both_scenarios(full, rows, scenario):
    _, _, panels, _ = full
    panel = panels[scenario]
    decision, checks = decide.decide(
        online.open_rates(panel),
        did.did(panel),
        head_to_head.compare(_unexposed(rows[scenario]), "primary", n_boot=200),
    )
    assert decision == "keep the challenger"
    assert not any(c.worse for c in checks)


def test_decision_rolls_back_when_the_did_shows_harm(full, rows):
    _, _, panels, _ = full
    harmful = did.Estimate("DiD", 0.6, 0.45, 0.8, 0.001)
    decision, checks = decide.decide(
        online.open_rates(panels["null"]),
        harmful,
        head_to_head.compare(_unexposed(rows["null"]), "primary", n_boot=200),
    )
    assert decision == "roll back to the incumbent"
    assert [c.worse for c in checks] == [False, True, False]
