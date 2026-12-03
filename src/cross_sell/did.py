"""Opener vs non-opener difference-in-differences on the five-slot hit.

Treatment is *seeing* the slots (opening the email); control is the same cohort's
non-openers, who were sent the same kind of list and never saw it. The period
contrast is the switch from the incumbent to the challenger. With a Poisson model
and ``log(expected hits)`` as offset, exp(coefficient of opened x post) is the
ratio of the challenger's exposure effect to the incumbent's, net of each list's
base rates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.genmod.families import Poisson

from cross_sell import catalogue as cat
from cross_sell import online
from cross_sell.world import World, line_outcomes


@dataclass(frozen=True)
class Estimate:
    label: str
    ratio: float
    lo: float
    hi: float
    p: float

    def covers(self, value: float) -> bool:
        return self.lo <= value <= self.hi


def _prepare(panel: pd.DataFrame, outcome: str, expected: str) -> pd.DataFrame:
    data = panel[panel[expected] > 0].copy()
    data["y"] = data[outcome].astype(float)
    data["log_expected"] = np.log(data[expected])
    data["treated"] = data["opened"].astype(float)
    data["after"] = data["post"].astype(float)
    week = pd.to_datetime(data["list_date"]).dt.to_period("W").astype(str)
    data["cluster"] = pd.factorize(data["registered_line"] + "|" + week)[0]
    return data


def _fit(data: pd.DataFrame, formula: str, offset: bool):
    model = smf.glm(
        formula,
        data=data,
        family=Poisson(),
        offset=data["log_expected"] if offset else None,
    )
    return model.fit(cov_type="cluster", cov_kwds={"groups": data["cluster"].to_numpy()})


def _estimate(fit, term: str, label: str) -> Estimate:
    b, se = fit.params[term], fit.bse[term]
    return Estimate(
        label,
        float(np.exp(b)),
        float(np.exp(b - 1.96 * se)),
        float(np.exp(b + 1.96 * se)),
        float(fit.pvalues[term]),
    )


def did(
    panel: pd.DataFrame,
    outcome: str = "hit",
    expected: str = "expected",
    offset: bool = True,
    label: str = "DiD: five-slot hit",
) -> Estimate:
    data = _prepare(panel, outcome, expected)
    fit = _fit(data, "y ~ treated * after", offset)
    return _estimate(fit, "treated:after", label)


def triple_difference(panel: pd.DataFrame) -> Estimate:
    """Stack the slot outcome and the negative control; the opened x post x slot term
    nets out any post-switch change in how much more openers convert in general."""
    hit = _prepare(panel, "hit", "expected").assign(slot=1.0)
    control = _prepare(panel, "control", "control_expected").assign(slot=0.0)
    data = pd.concat([hit, control], ignore_index=True)
    fit = _fit(data, "y ~ treated * after * slot", offset=True)
    return _estimate(fit, "treated:after:slot", "DDD: hit net of negative control")


def naive_before_after(panel: pd.DataFrame) -> float:
    """Openers' observed/expected after the switch over before: no control group."""
    opened = panel[panel["opened"]]
    by = opened.groupby("post")[["hit", "expected"]].sum()
    ratio = by["hit"] / by["expected"]
    return float(ratio[True] / ratio[False])


@dataclass(frozen=True)
class EventStudy:
    table: pd.DataFrame  # month, ratio, lo, hi (opened vs not, relative to base month)
    base_month: str
    wald: float
    df: int
    p: float


def event_study(
    panel: pd.DataFrame, outcome: str = "hit", expected: str = "expected"
) -> EventStudy:
    """Monthly opener/non-opener ratio relative to the last full pre-switch month, and a
    joint Wald test that every pre-switch month equals it."""
    data = _prepare(panel, outcome, expected)
    data["m"] = data["month"].astype(str)
    pre_months = sorted(data.loc[data["after"] == 0, "m"].unique())
    base = pre_months[-1]
    months = [m for m in sorted(data["m"].unique()) if m != base]
    for m in months:
        data[f"t_{m.replace('-', '_')}"] = (data["m"] == m) * data["treated"]
    terms = [f"t_{m.replace('-', '_')}" for m in months]
    fit = _fit(data, "y ~ C(m) + treated + " + " + ".join(terms), offset=True)
    rows = []
    for m, t in zip(months, terms, strict=True):
        b, se = fit.params[t], fit.bse[t]
        rows.append(
            {
                "month": m,
                "post": m not in pre_months,
                "ratio": np.exp(b),
                "lo": np.exp(b - 1.96 * se),
                "hi": np.exp(b + 1.96 * se),
            }
        )
    pre_terms = [t for m, t in zip(months, terms, strict=True) if m in pre_months]
    b = fit.params[pre_terms].to_numpy()
    v = fit.cov_params().loc[pre_terms, pre_terms].to_numpy()
    wald = float(b @ np.linalg.solve(v, b))
    return EventStudy(
        pd.DataFrame(rows), base, wald, len(pre_terms), float(stats.chi2.sf(wald, len(pre_terms)))
    )


def opener_advantage_by_line_kind(world: World, slots: pd.DataFrame) -> Estimate:
    """Before the switch, on lines the slots did not show: does openers' conversion
    advantage differ between accessory and main lines?

    The two systems recommend different line mixes (popular main lines vs accessory
    complements). If openers' advantage were larger for accessories, the opener
    contrast would rise at the switch with no exposure effect at all.
    """
    cohort = world.cohort
    pre = cohort[cohort["sent"] & (cohort["list_date"] < world.config.switch)]
    lines = line_outcomes(pre, world.cohort_lines, slots, world.items, 0.0)
    lines = lines.merge(pre[["row_id", "registered_line", "opened", "list_date"]], on="row_id")
    lines = lines[~lines["in_slots"] & (lines["line"] != lines["registered_line"])].copy()
    lines["month"] = pd.to_datetime(lines["list_date"]).dt.to_period("M")
    lines = lines.merge(online.base_rates(world), on=["month", "line"], how="left")
    kinds = cat.lines_frame().set_index("line")["kind"]
    lines = lines[lines["rate"] > 0].assign(
        y=lines["converted"].astype(float),
        log_expected=np.log(lines["rate"]),
        treated=lines["opened"].astype(float),
        accessory=(lines["line"].map(kinds) == "accessory").astype(float),
    )
    week = pd.to_datetime(lines["list_date"]).dt.to_period("W").astype(str)
    lines["cluster"] = pd.factorize(lines["registered_line"] + "|" + week)[0]
    fit = _fit(lines, "y ~ treated * accessory", offset=True)
    return _estimate(fit, "treated:accessory", "Opener advantage, accessory / main lines")


def true_ratio(world: World, slots: pd.DataFrame, effect: float) -> float:
    """The estimand, computed exactly: for openers, the multiplicative effect of seeing
    the slots on expected hits after the switch, divided by the same before it."""
    cohort = world.cohort
    seen = line_outcomes(cohort, world.cohort_lines, slots, world.items, effect)
    unseen = line_outcomes(cohort, world.cohort_lines, slots, world.items, 0.0)
    p_seen = online.exact_hit_probability(seen, cohort)
    p_unseen = online.exact_hit_probability(unseen, cohort)
    opened = cohort[cohort["opened"]]
    post = opened["list_date"] >= world.config.switch

    def effect_in(rows: pd.Series) -> float:
        ids = opened.loc[rows, "row_id"]
        return p_seen[ids].sum() / p_unseen[ids].sum()

    return effect_in(post) / effect_in(~post)
