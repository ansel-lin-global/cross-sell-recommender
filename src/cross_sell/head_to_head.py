"""Which list better matches what members do next? Both real lists, same members.

After the switch, every cohort row has the challenger's list (what was sent) and the
incumbent's list (what it would have received). Members who never saw either list
(sent but not opened, or not sent during the pause) give an unbiased accuracy
comparison: their outcomes cannot depend on the list. Exposed members are reported
separately because seeing the challenger's list can only help the challenger.

This measures accuracy, not incremental effect.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from cross_sell import db, online
from cross_sell.world import World, line_outcomes


def _slot_lines(slots: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    return (
        slots.merge(items[["item_id", "line"]], on="item_id")[["row_id", "line"]]
        .drop_duplicates()
        .assign(shown=True)
    )


def comparison_rows(
    con: duckdb.DuckDBPyConnection, world: World, live: pd.DataFrame, effect: float
) -> pd.DataFrame:
    """Per post-switch row: exposure group, hit and expected hit under each system's list,
    with and without counting the registered line."""
    cohort = world.cohort
    post = cohort[cohort["list_date"] >= world.config.switch]
    challenger = live[live["row_id"].isin(post["row_id"])]
    incumbent = db.run_sql(con, "incumbent")
    incumbent = incumbent[incumbent["row_id"].isin(post["row_id"])]

    # Outcomes are what actually happened: only openers saw a list, the challenger's.
    outcomes = line_outcomes(post, world.cohort_lines, challenger, world.items, effect)
    outcomes = outcomes.merge(post[["row_id", "registered_line"]], on="row_id")
    rates = online.base_rates(world)

    out = post[["row_id", "list_date", "registered_line", "sent", "opened"]].copy()
    out["group"] = np.select(
        [out["opened"], out["sent"]], ["exposed", "sent, not opened"], "not sent"
    )
    for name, slots in (("challenger", challenger), ("incumbent", incumbent)):
        shown = outcomes.merge(_slot_lines(slots, world.items), on=["row_id", "line"])
        cross = shown[shown["line"] != shown["registered_line"]]
        out[f"hit_{name}"] = out["row_id"].map(cross.groupby("row_id")["converted"].any())
        out[f"hit_{name}_incl_reg"] = out["row_id"].map(shown.groupby("row_id")["converted"].any())
        out[f"expected_{name}"] = out["row_id"].map(
            online.expected_hits(slots, post, world.items, rates)
        )
        out[f"expected_{name}_incl_reg"] = out["row_id"].map(
            online.expected_hits(slots, post, world.items, rates, exclude_registered=False)
        )
    hits = [c for c in out if c.startswith("hit_")]
    out[hits] = out[hits].fillna(False).astype(bool)
    week = pd.to_datetime(out["list_date"]).dt.to_period("W").astype(str)
    out["cluster"] = out["registered_line"] + "|" + week
    return out.reset_index(drop=True)


@dataclass(frozen=True)
class HeadToHead:
    label: str
    n: int
    hit_challenger: float
    hit_incumbent: float
    only_challenger: int
    only_incumbent: int
    mcnemar_p: float
    lift_ratio: float  # (observed/expected challenger) / (observed/expected incumbent)
    lo: float
    hi: float


def compare(
    rows: pd.DataFrame,
    label: str,
    include_registered: bool = False,
    n_boot: int = 2000,
    seed: int = 0,
) -> HeadToHead:
    suffix = "_incl_reg" if include_registered else ""
    a, b = rows[f"hit_challenger{suffix}"], rows[f"hit_incumbent{suffix}"]
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0

    # Cluster bootstrap of the ratio of observed/expected ratios.
    sums = (
        rows.assign(a=a, b=b)
        .groupby("cluster")[["a", "b", "expected_challenger", "expected_incumbent"]]
        .sum()
    )
    arr = sums.to_numpy(dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(arr), size=(n_boot, len(arr)))
    s = arr[idx].sum(axis=1)
    draws = (s[:, 0] / s[:, 2]) / (s[:, 1] / s[:, 3])
    total = arr.sum(axis=0)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return HeadToHead(
        label,
        len(rows),
        float(a.mean()),
        float(b.mean()),
        only_a,
        only_b,
        float(p),
        float((total[0] / total[2]) / (total[1] / total[3])),
        float(lo),
        float(hi),
    )


def summary(rows: pd.DataFrame, n_boot: int = 2000) -> list[HeadToHead]:
    unexposed = rows[rows["group"] != "exposed"]
    out = [compare(unexposed, "unexposed (primary)", n_boot=n_boot)]
    for group in ("sent, not opened", "not sent"):
        out.append(compare(rows[rows["group"] == group], f"  {group}", n_boot=n_boot))
    out.append(
        compare(rows[rows["group"] == "exposed"], "exposed (biased to challenger)", n_boot=n_boot)
    )
    out.append(
        compare(
            unexposed, "unexposed, counting registered line", include_registered=True, n_boot=n_boot
        )
    )
    return out
