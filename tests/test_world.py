import numpy as np
import pandas as pd

from cross_sell import db
from cross_sell.world import build_world, line_outcomes
from tests.conftest import SMALL


def test_same_seed_gives_identical_tables(world):
    again = build_world(SMALL)
    for name, frame in world.tables().items():
        pd.testing.assert_frame_equal(frame, again.tables()[name], obj=name)


def test_different_seed_changes_the_world(world):
    other = build_world(SMALL.__class__(n_users=SMALL.n_users, seed=SMALL.seed + 1))
    assert not world.events.equals(other.events)


def _view_lift(world, home: str, line: str) -> float:
    """Share of `line` in views by users whose main product is `home`, vs all views."""
    views = world.events[world.events["event_type"] == "view"]
    views = views.merge(world.items[["item_id", "line"]], on="item_id").merge(
        world.users[["user_id", "home_line"]], on="user_id"
    )
    in_group = views[views["home_line"] == home]
    return (in_group["line"] == line).mean() / (views["line"] == line).mean()


def test_planted_complements_are_browsed_together(world):
    assert _view_lift(world, "laptop", "mouse") > 1.5
    assert _view_lift(world, "laptop", "router") < 1.2


def test_most_conversions_are_not_visible_online(world):
    # Members who never shop online still register products.
    offline_users = set(world.users.loc[~world.users["online"], "user_id"])
    regs = world.registrations
    assert regs["user_id"].isin(offline_users).mean() > 0.5


def test_null_scenario_outcomes_ignore_the_list_and_opening(world, con):
    slots = db.run_sql(con, "incumbent")
    with_list = line_outcomes(world.cohort, world.cohort_lines, slots, world.items, effect=0.0)
    no_list = line_outcomes(world.cohort, world.cohort_lines, slots.iloc[:0], world.items, 0.0)
    assert with_list["converted"].equals(no_list["converted"])


def test_effect_scenario_only_lifts_opened_rows_with_complement_slots(world, con):
    slots = db.run_sql(con, "incumbent")
    base = line_outcomes(world.cohort, world.cohort_lines, slots, world.items, effect=0.0)
    lifted = line_outcomes(world.cohort, world.cohort_lines, slots, world.items, effect=1.5)
    changed = base["p"].to_numpy() != lifted["p"].to_numpy()
    rows = lifted.loc[changed].merge(world.cohort, on="row_id")
    assert changed.any()
    assert rows["opened"].all()
    assert lifted.loc[changed, "in_slots"].all()
    # Common random numbers: lifting probabilities can only add conversions.
    assert (lifted["converted"].to_numpy() >= base["converted"].to_numpy()).all()


def test_unsent_rows_are_never_opened(world):
    assert not (world.cohort["opened"] & ~world.cohort["sent"]).any()
    paused = world.cohort[~world.cohort["sent"]]
    start, end = world.config.pause
    assert paused["list_date"].between(start, end).all()


def test_incumbent_gives_five_slots_to_every_row(con, world):
    slots = db.run_sql(con, "incumbent")
    counts = slots.groupby("row_id").size()
    assert len(counts) == len(world.cohort)
    assert (counts == 5).all()
    assert np.isin(slots["source"].unique(), ["model", "popular"]).all()
