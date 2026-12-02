"""What a randomised test of the challenger would need."""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import pandas as pd

from cross_sell import db, online, power
from cross_sell.serve import serve
from cross_sell.world import World, line_outcomes


@dataclass(frozen=True)
class TrueLift:
    metric: str
    incumbent: float
    challenger: float

    @property
    def lift(self) -> float:
        return self.challenger / self.incumbent - 1


def true_lifts(con: duckdb.DuckDBPyConnection, world: World, effect: float) -> list[TrueLift]:
    """Exact per-arm means for post-switch openers if each arm saw one system's list.

    Requires the weekly similarity models to be trained already.
    """
    cohort = world.cohort
    rows = cohort[(cohort["list_date"] >= world.config.switch) & cohort["opened"]]["row_id"]
    incumbent = db.run_sql(con, "incumbent")
    challenger = serve(con, cohort)
    arms = {
        name: line_outcomes(cohort, world.cohort_lines, slots, world.items, effect)
        for name, slots in (("incumbent", incumbent), ("challenger", challenger))
    }
    out = []
    for metric, fn in (
        ("five-slot hit", online.exact_hit_probability),
        ("any cross-line conversion", online.exact_any_conversion),
    ):
        means = {name: fn(o, cohort).reindex(rows).mean() for name, o in arms.items()}
        out.append(TrueLift(metric, means["incumbent"], means["challenger"]))
    return out


def power_table(
    baselines: dict[str, float],
    opened_per_day: float,
    lifts: tuple[float, ...] = (0.1, 0.2, 0.3, 0.5),
) -> pd.DataFrame:
    """Months a two-arm test needs, per outcome metric and relative lift."""
    rows = []
    for lift in lifts:
        row: dict[str, float] = {"lift": lift}
        for metric, baseline in baselines.items():
            n = power.required_per_arm(baseline, lift)
            row[metric] = power.months_needed(n, opened_per_day)
        rows.append(row)
    return pd.DataFrame(rows)
