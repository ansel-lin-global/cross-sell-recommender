from datetime import date

import pandas as pd
import pytest

from cross_sell.serve import ServeParams, mondays, serve, train_weekly
from tests.failure_modes import top_ten_then_filter

MODEL_DATE = date(2025, 6, 2)


@pytest.fixture(scope="module")
def visitors(con, world):
    """Online visitors with no registered line: only item seeds and other registrations."""
    train_weekly(con, [MODEL_DATE])
    recent = world.events[world.events["event_date"] >= date(2025, 3, 4)]
    users = recent.loc[recent["event_date"] < MODEL_DATE, "user_id"].unique()
    return pd.DataFrame(
        {"row_id": range(len(users)), "user_id": users, "list_date": MODEL_DATE}
    ).assign(registered_line=None)


def _personal_share(slots: pd.DataFrame) -> float:
    return (slots["source"] != "popular").mean()


def test_top_ten_then_filter_falls_back_to_popularity_more_often(con, visitors):
    naive = serve(con, visitors, top_ten_then_filter())
    filtered_first = serve(con, visitors, ServeParams())
    assert _personal_share(filtered_first) > _personal_share(naive)


def test_no_slot_shares_a_line_with_its_seed_or_the_registered_line(con, world):
    train_weekly(con, [MODEL_DATE])
    cohort = world.cohort[world.cohort["list_date"] >= MODEL_DATE].head(2_000)
    slots = serve(con, cohort).merge(world.items[["item_id", "line"]], on="item_id")
    slots = slots.merge(cohort[["row_id", "registered_line"]], on="row_id")
    assert (slots["line"] != slots["registered_line"]).all()

    by_line = slots[slots["source"] == "registered_line"]
    assert (by_line["line"] != by_line["registered_line"]).all()


def test_item_seed_candidates_are_never_from_the_seed_line(con, world, visitors):
    slots = serve(con, visitors)
    line = world.items.set_index("item_id")["line"]
    purchases = world.events[
        (world.events["event_type"] == "purchase")
        & (world.events["event_date"] < MODEL_DATE)
        & (world.events["event_date"] >= date(2025, 3, 4))
    ]
    latest = purchases.sort_values(["event_date", "item_id"], ascending=[True, False])
    latest = latest.groupby("user_id").tail(1)
    seed_line = visitors.merge(latest, on="user_id").set_index("row_id")["item_id"].map(line)
    first = slots[slots["source"] == "purchase"]
    assert len(first) > 0
    assert (first["item_id"].map(line) != first["row_id"].map(seed_line)).all()


def test_every_row_gets_five_distinct_slots(con, visitors):
    slots = serve(con, visitors)
    per_row = slots.groupby("row_id")["item_id"].agg(["size", "nunique"])
    assert len(per_row) == len(visitors)
    assert (per_row["size"] == 5).all()
    assert (per_row["nunique"] == 5).all()
    assert set(slots["slot"]) == {1, 2, 3, 4, 5}


def test_rows_use_the_latest_model_trained_on_or_before_their_date(con, world):
    rows = world.cohort[world.cohort["list_date"] == date(2025, 6, 1)]
    train_weekly(con, [date(2025, 5, 5)])
    may_only = serve(con, rows)
    train_weekly(con, [date(2025, 5, 5), MODEL_DATE])
    both = serve(con, rows)
    pd.testing.assert_frame_equal(may_only, both)
    train_weekly(con, [MODEL_DATE])


def test_mondays_lists_every_monday_in_range():
    days = mondays(date(2025, 1, 1), date(2025, 1, 31))
    assert days == [date(2025, 1, 6), date(2025, 1, 13), date(2025, 1, 20), date(2025, 1, 27)]
