"""DiD on the full-size world: the estimates are only meaningful at realistic volume."""

import numpy as np
import pytest

from cross_sell import db, did, online
from cross_sell.config import SCENARIOS, WorldConfig
from cross_sell.world import build_world


@pytest.fixture(scope="module")
def full():
    world = build_world(WorldConfig())
    con = db.connect()
    db.load_world(con, world)
    slots = online.live_slots(con, world)
    panels = {name: online.send_panel(world, slots, e) for name, e in SCENARIOS.items()}
    truths = {name: did.true_ratio(world, slots, e) for name, e in SCENARIOS.items()}
    return world, slots, panels, truths


def test_null_scenario_has_a_true_ratio_of_one(full):
    _, _, _, truths = full
    assert truths["null"] == pytest.approx(1.0)
    assert truths["effect"] > 1.3


@pytest.mark.parametrize("scenario", ["effect", "null"])
def test_did_interval_covers_the_true_ratio(full, scenario):
    _, _, panels, truths = full
    assert did.did(panels[scenario]).covers(truths[scenario])


def test_did_detects_the_planted_effect(full):
    _, _, panels, _ = full
    assert did.did(panels["effect"]).lo > 1


@pytest.mark.parametrize("scenario", ["effect", "null"])
def test_naive_before_after_credits_relevance_as_effect(full, scenario):
    """Without non-openers as a control, the challenger's better-matched lines look like
    an exposure effect, even when there is none."""
    _, _, panels, truths = full
    naive = did.naive_before_after(panels[scenario])
    assert naive > did.did(panels[scenario]).hi
    assert naive / truths[scenario] > 1.5


@pytest.mark.parametrize("scenario", ["effect", "null"])
def test_dropping_the_offset_moves_the_estimate_away_from_the_truth(full, scenario):
    _, _, panels, truths = full
    with_offset = did.did(panels[scenario]).ratio
    without = did.did(panels[scenario], offset=False).ratio
    truth = truths[scenario]
    assert abs(np.log(without / truth)) > abs(np.log(with_offset / truth))


def test_negative_control_shows_no_change_in_opener_activity(full):
    _, _, panels, _ = full
    assert did.did(panels["effect"], "control", "control_expected").covers(1.0)


def test_pre_switch_months_show_no_trend_violation(full):
    _, _, panels, _ = full
    study = did.event_study(panels["null"])
    assert study.df == 7
    assert study.p > 0.05
    assert not study.table.loc[~study.table["post"], "month"].eq(study.base_month).any()


def test_opener_advantage_is_the_same_for_accessory_and_main_lines(full):
    world, slots, _, _ = full
    assert did.opener_advantage_by_line_kind(world, slots).covers(1.0)
