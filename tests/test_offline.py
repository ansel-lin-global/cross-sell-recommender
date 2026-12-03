from datetime import date

import pandas as pd
import pytest

from cross_sell import db, offline
from cross_sell.serve import serve, train_weekly

ANCHORS = offline.ANCHORS[:4]


@pytest.fixture(scope="module")
def results(con):
    variants = tuple(v for v in offline.VARIANTS if v.name in {"popular", "naive", "default"})
    return offline.backtest(con, variants, ANCHORS)


def test_ground_truth_never_shares_the_primary_seed_line(con, world):
    rows = offline.cases(con, ANCHORS).dropna(subset=["truth_item"])
    line = world.items.set_index("item_id")["line"]
    assert len(rows) > 0
    assert (rows["truth_item"].map(line) != rows["seed_line"]).all()


def test_no_event_on_or_after_the_anchor_changes_what_is_served(con, world):
    anchor = ANCHORS[0]
    cases = offline.cases(con, [anchor])
    targets = offline._targets(cases)

    train_weekly(con, [anchor])
    full = serve(con, targets)

    past = db.connect()
    db.load_world(past, world)
    past.execute("DELETE FROM events WHERE event_date >= ?", [anchor])
    past.execute("DELETE FROM registrations WHERE reg_date >= ?", [anchor])
    train_weekly(past, [anchor])
    pd.testing.assert_frame_equal(full, serve(past, targets))


def test_filter_first_beats_naive_after_adjusting_for_popularity(results):
    summary = offline.summarize(results, n_boot=200).set_index("variant")
    assert summary.loc["default", "lift_lo"] > summary.loc["naive", "lift_hi"]
    assert summary.loc["naive", "lift"] > summary.loc["popular", "lift"]


def test_every_seeded_user_is_scored_once_per_variant_and_anchor(results):
    counts = results.groupby(["variant", "anchor", "user_id"]).size()
    assert (counts == 1).all()
    assert results.groupby("variant").size().nunique() == 1


def test_expected_hits_match_a_hand_worked_list():
    cases = pd.DataFrame(
        {
            "anchor": [date(2025, 4, 7)] * 4,
            "user_id": [1, 2, 3, 4],
            "seed_line": ["laptop"] * 4,
            "truth_item": ["mouse-01", "mouse-01", "bag-01", None],
        }
    )
    slots = pd.DataFrame(
        {
            "anchor": [date(2025, 4, 7)] * 3,
            "user_id": [4, 4, 4],
            "item_id": ["mouse-01", "bag-01", "dock-01"],
        }
    )
    # Rates among the 4 seeded users: mouse 2/4, bag 1/4, dock 0.
    expected = offline._expected_hits(cases, slots)
    assert expected.loc[(date(2025, 4, 7), 4)] == pytest.approx(1 - 0.5 * 0.75)


def test_paired_difference_is_zero_against_itself(results):
    p = offline.paired(results, "default", "default", n_boot=100)
    assert p["diff"] == 0
    assert p["anchors_won"] == 0
