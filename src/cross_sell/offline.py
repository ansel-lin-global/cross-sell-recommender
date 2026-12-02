"""Rolling-origin offline backtest of the recommender."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import duckdb
import numpy as np
import pandas as pd

from cross_sell import db
from cross_sell.serve import ServeParams, mondays, serve, train_weekly
from cross_sell.train import TrainParams

# Twelve weekly anchors. The last 30-day test window ends before the switch date, so
# the recommender being evaluated never influenced the behaviour it is scored on.
ANCHORS = mondays(date(2025, 4, 7), date(2025, 6, 23))
HORIZON_DAYS = 30


@dataclass(frozen=True)
class Variant:
    name: str
    description: str
    train: TrainParams = field(default_factory=TrainParams)
    serve: ServeParams = field(default_factory=ServeParams)


VARIANTS = (
    Variant("popular", "popularity top 5 only", serve=ServeParams(candidate_depth=0)),
    Variant("naive", "top 10, then drop same-line", serve=ServeParams(candidate_depth=10)),
    Variant("default", "drop same-line, then top 5 of 50"),
    Variant(
        "co_users_5", "default, serve pairs from 5 co-users", serve=ServeParams(min_co_users=5)
    ),
    Variant(
        "co_users_20", "default, serve pairs from 20 co-users", serve=ServeParams(min_co_users=20)
    ),
    Variant(
        "co_users_40", "default, serve pairs from 40 co-users", serve=ServeParams(min_co_users=40)
    ),
    Variant(
        "depth_200",
        "default, candidates from top 200",
        train=TrainParams(top_n=200),
        serve=ServeParams(candidate_depth=200),
    ),
    Variant("alpha_0", "default, no popularity penalty", train=TrainParams(alpha=0.0)),
    Variant("alpha_1", "default, full popularity penalty", train=TrainParams(alpha=1.0)),
)


def cases(con: duckdb.DuckDBPyConnection, anchors: list[date] = ANCHORS) -> pd.DataFrame:
    """One row per (anchor, user, truth item); truth_item is NULL for users without one."""
    frames = [
        db.run_sql(con, "offline_cases", anchor=a, horizon_days=HORIZON_DAYS).assign(anchor=a)
        for a in anchors
    ]
    return pd.concat(frames, ignore_index=True)


def _targets(case_rows: pd.DataFrame) -> pd.DataFrame:
    users = case_rows[["anchor", "user_id"]].drop_duplicates().reset_index(drop=True)
    return users.assign(row_id=np.arange(len(users)), list_date=users["anchor"]).assign(
        registered_line=None
    )


HEAD_ITEMS = 20


def _head_items(con: duckdb.DuckDBPyConnection, anchors: list[date]) -> dict[date, set[str]]:
    """The HEAD_ITEMS most-viewed items in the 90 days before each anchor."""
    out = {}
    for a in anchors:
        rows = con.execute(
            "SELECT item_id FROM events WHERE event_type = 'view' "
            "AND event_date >= ? - INTERVAL 90 DAY AND event_date < ? "
            "GROUP BY item_id ORDER BY count(*) DESC, item_id LIMIT ?",
            [a, a, HEAD_ITEMS],
        ).fetchall()
        out[a] = {r[0] for r in rows}
    return out


def _expected_hits(case_rows: pd.DataFrame, slots: pd.DataFrame) -> pd.Series:
    """Chance a user would hit the list by buying at the population rate.

    Each item's rate is the share of the anchor's seeded users who bought it in the
    horizon. A list of bestsellers has a high expected hit, so observed / expected
    separates relevance from recommending what people buy anyway.
    """
    users = case_rows.groupby("anchor")["user_id"].nunique().rename("n_users")
    bought = case_rows.dropna(subset=["truth_item"]).groupby(["anchor", "truth_item"]).size()
    rate = (bought / users).rename("rate").reset_index().rename(columns={"truth_item": "item_id"})
    with_rate = slots.merge(rate, on=["anchor", "item_id"], how="left").fillna({"rate": 0.0})
    miss = (1 - with_rate["rate"]).groupby([with_rate["anchor"], with_rate["user_id"]]).prod()
    return (1 - miss).rename("expected")


def score_variant(
    con: duckdb.DuckDBPyConnection, case_rows: pd.DataFrame, variant: Variant
) -> pd.DataFrame:
    """Per (anchor, user): covered, and for users with truth: hit, recall, ndcg."""
    anchors = sorted(case_rows["anchor"].unique())
    train_weekly(con, anchors, variant.train, table="similarity")
    targets = _targets(case_rows)
    slots = serve(con, targets, variant.serve).merge(
        targets[["row_id", "anchor", "user_id"]], on="row_id"
    )
    head = _head_items(con, anchors)
    slots["head"] = [
        item in head[a] for a, item in zip(slots["anchor"], slots["item_id"], strict=True)
    ]
    head_share = slots.groupby(["anchor", "user_id"])["head"].mean().rename("head_share")
    expected = _expected_hits(case_rows, slots)
    covered = (
        slots.assign(personal=slots["source"] != "popular")
        .groupby(["anchor", "user_id"])["personal"]
        .any()
        .rename("covered")
    )
    truth = case_rows.dropna(subset=["truth_item"])
    hits = slots.merge(
        truth.rename(columns={"truth_item": "item_id"}),
        on=["anchor", "user_id", "item_id"],
        how="inner",
    )
    hits = hits.assign(gain=1 / np.log2(hits["slot"] + 1))
    n_truth = truth.groupby(["anchor", "user_id"]).size().rename("n_truth")
    per_user = (
        covered.to_frame()
        .join(head_share)
        .join(expected)
        .join(n_truth, how="left")
        .join(
            hits.groupby(["anchor", "user_id"]).agg(n_hit=("item_id", "size"), dcg=("gain", "sum"))
        )
        .fillna({"n_truth": 0, "n_hit": 0, "dcg": 0.0})
        .reset_index()
    )
    ideal = (
        per_user["n_truth"]
        .clip(upper=5)
        .map(lambda k: sum(1 / np.log2(i + 2) for i in range(int(k))))
    )
    evaluated = per_user["n_truth"] > 0
    per_user["evaluated"] = evaluated
    per_user["hit"] = evaluated & (per_user["n_hit"] > 0)
    per_user["recall"] = np.where(evaluated, per_user["n_hit"] / per_user["n_truth"].clip(1), 0)
    per_user["ndcg"] = np.where(evaluated, per_user["dcg"] / ideal.where(ideal > 0, 1), 0)
    return per_user.assign(variant=variant.name)


def backtest(
    con: duckdb.DuckDBPyConnection,
    variants: tuple[Variant, ...] = VARIANTS,
    anchors: list[date] = ANCHORS,
) -> pd.DataFrame:
    case_rows = cases(con, anchors)
    return pd.concat([score_variant(con, case_rows, v) for v in variants], ignore_index=True)


def _cluster_bootstrap(
    per_user: pd.DataFrame,
    num: str,
    n_boot: int,
    rng: np.random.Generator,
    den: str | None = None,
) -> np.ndarray:
    """Pooled ratio sum(num) / sum(den) over evaluated rows (den defaults to a count),
    resampling users with all their anchors, so repeat users are not treated as
    independent."""
    ev = per_user[per_user["evaluated"]]
    by_user = ev.groupby("user_id")
    top = by_user[num].sum().to_numpy(dtype=float)
    bottom = (by_user[den].sum() if den else by_user.size()).to_numpy(dtype=float)
    idx = rng.integers(0, len(top), size=(n_boot, len(top)))
    return top[idx].sum(axis=1) / bottom[idx].sum(axis=1)


def summarize(results: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Pooled metrics per variant, with user-cluster bootstrap intervals on hit rate and
    on lift (observed / expected hits)."""
    rows = []
    for name, group in results.groupby("variant", sort=False):
        ev = group[group["evaluated"]]
        draws = _cluster_bootstrap(group, "hit", n_boot, np.random.default_rng(seed))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        lift = _cluster_bootstrap(group, "hit", n_boot, np.random.default_rng(seed), "expected")
        lift_lo, lift_hi = np.percentile(lift, [2.5, 97.5])
        rows.append(
            {
                "variant": name,
                "coverage": group["covered"].mean(),
                "head_share": group["head_share"].mean(),
                "hit_rate": ev["hit"].mean(),
                "hit_lo": lo,
                "hit_hi": hi,
                "recall": ev["recall"].mean(),
                "ndcg": ev["ndcg"].mean(),
                "lift": ev["hit"].sum() / ev["expected"].sum(),
                "lift_lo": lift_lo,
                "lift_hi": lift_hi,
            }
        )
    return pd.DataFrame(rows)


def paired(
    results: pd.DataFrame, a: str, b: str, n_boot: int = 2000, seed: int = 0
) -> dict[str, float]:
    """Hit-rate difference a - b on the same users, with a user-cluster bootstrap CI,
    and the number of anchors where a beats b."""
    keys = ["anchor", "user_id"]
    left = results[results["variant"] == a].set_index(keys)
    right = results[results["variant"] == b].set_index(keys)
    joined = left[["evaluated", "hit"]].join(right[["hit"]].rename(columns={"hit": "hit_b"}))
    joined = joined.reset_index()
    joined["diff"] = joined["hit"].astype(float) - joined["hit_b"].astype(float)
    draws = _cluster_bootstrap(joined, "diff", n_boot, np.random.default_rng(seed))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    by_anchor = joined[joined["evaluated"]].groupby("anchor")[["hit", "hit_b"]].mean()
    return {
        "diff": joined.loc[joined["evaluated"], "diff"].mean(),
        "lo": lo,
        "hi": hi,
        "anchors_won": int((by_anchor["hit"] > by_anchor["hit_b"]).sum()),
        "anchors": len(by_anchor),
    }
