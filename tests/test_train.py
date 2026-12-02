from datetime import date

import pandas as pd
import pytest

from cross_sell import db
from cross_sell.train import TrainParams, train_similarity
from tests.failure_modes import uncapped

TRAIN_END = date(2025, 6, 1)
SMALL_SUPPORT = {"min_item_users": 1, "min_co_users": 3}


def _events_con(rows: list[tuple[int, str, str, int]]):
    """rows: (user_id, item_id, event_type, repeat) all on one day before TRAIN_END."""
    expanded = [
        (user, item, date(2025, 5, 20), kind)
        for user, item, kind, repeat in rows
        for _ in range(repeat)
    ]
    con = db.connect()
    frame = pd.DataFrame(expanded, columns=["user_id", "item_id", "event_date", "event_type"])
    con.register("_frame", frame)
    con.execute("CREATE TABLE events AS SELECT * FROM _frame")
    return con


@pytest.fixture
def heavy_user_con():
    # Users 1-2 view A and C once; a heavy user views A and C 100 times each in a day.
    # Users 4-10 view A and B once.
    rows = [(1, "A", "view", 1), (2, "A", "view", 1), (1, "C", "view", 1), (2, "C", "view", 1)]
    rows += [(3, "A", "view", 100), (3, "C", "view", 100)]
    rows += [(u, item, "view", 1) for u in range(4, 11) for item in ("A", "B")]
    return _events_con(rows)


def _top_neighbour(sim: pd.DataFrame, seed: str) -> str:
    return sim[(sim["seed_item"] == seed) & (sim["rank"] == 1)]["rec_item"].item()


def test_uncapped_counts_let_one_heavy_user_pick_the_top_neighbour(heavy_user_con):
    naive = train_similarity(heavy_user_con, TRAIN_END, uncapped(**SMALL_SUPPORT))
    assert _top_neighbour(naive, "A") == "C"


def test_daily_caps_restore_the_neighbour_many_users_share(heavy_user_con):
    capped = train_similarity(heavy_user_con, TRAIN_END, TrainParams(**SMALL_SUPPORT))
    assert _top_neighbour(capped, "A") == "B"


def test_pairs_below_the_co_user_threshold_never_appear(con):
    sim = train_similarity(con, TRAIN_END, TrainParams(min_co_users=25))
    assert len(sim) > 0
    assert sim["co_users"].min() >= 25


def test_training_ignores_events_on_or_after_train_end():
    con = _events_con([(u, item, "view", 1) for u in range(1, 6) for item in ("A", "B")])
    con.execute("INSERT INTO events VALUES (9, 'Z', DATE '2025-06-01', 'view')")
    sim = train_similarity(con, TRAIN_END, TrainParams(min_item_users=1, min_co_users=1))
    assert "Z" not in set(sim["rec_item"]) | set(sim["seed_item"])


def _lists_containing_top_item(sim: pd.DataFrame, k: int = 10) -> int:
    top_item = sim.sort_values("rec_popularity").iloc[-1]["rec_item"]
    top_k = sim[sim["rank"] <= k]
    return top_k[top_k["rec_item"] == top_item]["seed_item"].nunique()


def test_popularity_penalty_stops_the_bestseller_dominating(con):
    plain = train_similarity(con, TRAIN_END, TrainParams(alpha=0.0))
    debiased = train_similarity(con, TRAIN_END, TrainParams(alpha=1.0))
    assert _lists_containing_top_item(plain) > _lists_containing_top_item(debiased)


def test_planted_complements_lead_the_cross_line_neighbours(con, world):
    sim = train_similarity(con, TRAIN_END)
    line = world.items.set_index("item_id")["line"]
    sim = sim.assign(seed_line=sim["seed_item"].map(line), rec_line=sim["rec_item"].map(line))
    laptop_cross = sim[(sim["seed_line"] == "laptop") & (sim["rec_line"] != "laptop")]
    counts = laptop_cross["rec_line"].value_counts()
    assert set(counts.index[:3]) == {"mouse", "bag", "dock"}
