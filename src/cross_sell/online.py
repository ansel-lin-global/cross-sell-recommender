"""What the email programme actually sent, and the online outcome metric.

Before the switch date every cohort row shows the incumbent's list; from the switch
date on, the challenger's. The primary outcome is a **five-slot hit**: within the
window, the member converts in a line shown in the slots, other than the line they
just registered (buying a second unit of that line is not a cross-sell, and a
popularity list recommends it far more often than a cross-sell list does).

Because the slots name lines with very different base rates, every hit has an
**expected hit**: the chance of converting in at least one slot line at the
population's monthly rate. Comparing observed with expected separates "recommended
lines people buy anyway" from "recommended well".
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from cross_sell import db
from cross_sell.serve import ServeParams, mondays, serve, train_weekly
from cross_sell.world import World, line_outcomes


def live_slots(
    con: duckdb.DuckDBPyConnection, world: World, params: ServeParams | None = None
) -> pd.DataFrame:
    """Slots each cohort row received: incumbent before the switch, challenger after."""
    switch = world.config.switch
    incumbent = db.run_sql(con, "incumbent").assign(system="incumbent")
    end = world.cohort["list_date"].max()
    train_weekly(con, mondays(world.config.start, end))
    challenger = serve(con, world.cohort, params).assign(system="challenger")
    before = world.cohort.loc[world.cohort["list_date"] < switch, "row_id"]
    return pd.concat(
        [
            incumbent[incumbent["row_id"].isin(before)],
            challenger[~challenger["row_id"].isin(before)],
        ],
        ignore_index=True,
    ).sort_values(["row_id", "slot"], ignore_index=True)


def base_rates(world: World) -> pd.DataFrame:
    """Share of all members who registered each line, per calendar month."""
    regs = world.registrations.assign(month=pd.to_datetime(world.registrations["reg_date"]))
    regs["month"] = regs["month"].dt.to_period("M")
    n_members = len(world.users)
    rates = regs.drop_duplicates(["user_id", "line", "month"]).groupby(["month", "line"]).size()
    return (rates / n_members).rename("rate").reset_index()


def expected_hits(
    slots: pd.DataFrame,
    cohort: pd.DataFrame,
    items: pd.DataFrame,
    rates: pd.DataFrame,
    exclude_registered: bool = True,
) -> pd.Series:
    """P(convert in at least one distinct line other than the registered one) at base
    rates, indexed by row_id. ``slots`` has ``row_id`` and either ``item_id`` or
    ``line``. Rows with no eligible line get 0."""
    rows = cohort[["row_id", "list_date", "registered_line"]].assign(
        month=pd.to_datetime(cohort["list_date"]).dt.to_period("M")
    )
    lines = slots if "line" in slots else slots.merge(items[["item_id", "line"]], on="item_id")
    lines = lines[["row_id", "line"]].drop_duplicates().merge(rows, on="row_id")
    if exclude_registered:
        lines = lines[lines["line"] != lines["registered_line"]]
    lines = lines.merge(rates, on=["month", "line"], how="left").fillna({"rate": 0.0})
    miss = (1 - lines["rate"]).groupby(lines["row_id"]).prod()
    return (1 - miss).reindex(cohort["row_id"], fill_value=0.0).rename("expected")


def exact_hit_probability(outcomes: pd.DataFrame, cohort: pd.DataFrame) -> pd.Series:
    """True P(five-slot hit) per row from the world's probabilities, not the draws."""
    rows = outcomes.merge(cohort[["row_id", "registered_line"]], on="row_id")
    eligible = rows[rows["in_slots"] & (rows["line"] != rows["registered_line"])]
    miss = (1 - eligible["p"]).groupby(eligible["row_id"]).prod()
    return (1 - miss).reindex(cohort["row_id"], fill_value=0.0)


def exact_any_conversion(outcomes: pd.DataFrame, cohort: pd.DataFrame) -> pd.Series:
    """True P(convert in any line other than the registered one) per row."""
    rows = outcomes.merge(cohort[["row_id", "registered_line"]], on="row_id")
    other = rows[rows["line"] != rows["registered_line"]]
    return 1 - (1 - other["p"]).groupby(other["row_id"]).prod()


def send_panel(world: World, slots: pd.DataFrame, effect: float) -> pd.DataFrame:
    """One row per sent email: period, month, opened, five-slot hit and its expected
    value, any cross-line conversion, and the negative-control outcome."""
    cohort = world.cohort
    outcomes = line_outcomes(cohort, world.cohort_lines, slots, world.items, effect)
    outcomes = outcomes.merge(cohort[["row_id", "registered_line"]], on="row_id")
    cross = outcomes[outcomes["line"] != outcomes["registered_line"]]
    hit = cross[cross["in_slots"]].groupby("row_id")["converted"].any()
    any_cross = cross.groupby("row_id")["converted"].any()
    # Negative control: lines the slots never showed (and not the registered line).
    control = cross[~cross["in_slots"]].groupby("row_id")["converted"].any()
    rates = base_rates(world)
    control_lines = cross.loc[~cross["in_slots"], ["row_id", "line"]]
    panel = cohort[cohort["sent"]].copy()
    panel["post"] = panel["list_date"] >= world.config.switch
    panel["month"] = pd.to_datetime(panel["list_date"]).dt.to_period("M")
    panel["hit"] = panel["row_id"].map(hit).fillna(False).astype(bool)
    panel["any_cross"] = panel["row_id"].map(any_cross).fillna(False).astype(bool)
    panel["expected"] = panel["row_id"].map(expected_hits(slots, cohort, world.items, rates))
    panel["control"] = panel["row_id"].map(control).fillna(False).astype(bool)
    panel["control_expected"] = panel["row_id"].map(
        expected_hits(control_lines, cohort, world.items, rates)
    )
    return panel.reset_index(drop=True)


def open_rates(panel: pd.DataFrame) -> pd.DataFrame:
    """Guardrail: open rate before and after the switch, with a normal-approx CI."""
    g = panel.groupby("post")["opened"].agg(["mean", "size"])
    half = 1.96 * np.sqrt(g["mean"] * (1 - g["mean"]) / g["size"])
    return g.assign(lo=g["mean"] - half, hi=g["mean"] + half)
