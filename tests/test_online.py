from datetime import date

import numpy as np
import pandas as pd
import pytest

from cross_sell import ab_design, db, online, power
from cross_sell.config import SCENARIOS
from cross_sell.world import line_outcomes


@pytest.fixture(scope="module")
def live(con, world):
    return online.live_slots(con, world)


def test_live_slots_switch_systems_on_the_switch_date(live, world):
    systems = live.drop_duplicates("row_id").merge(world.cohort, on="row_id")
    before = systems["list_date"] < world.config.switch
    assert (systems.loc[before, "system"] == "incumbent").all()
    assert (systems.loc[~before, "system"] == "challenger").all()


def test_open_rate_cannot_tell_two_lists_apart(con, world, live):
    """In a randomised test where only the slots differ, swapping which arm gets which
    list leaves each arm's open rate unchanged, while the slot outcome moves."""
    rng = np.random.default_rng(0)
    cohort = world.cohort
    arm = pd.Series(rng.random(len(cohort)) < 0.5, index=cohort["row_id"])
    incumbent = db.run_sql(con, "incumbent")
    challenger = live[live["system"] == "challenger"]
    sent = cohort[cohort["sent"] & (cohort["list_date"] >= world.config.switch)]

    def arm_metrics(b_gets_challenger: bool) -> pd.DataFrame:
        b_rows = arm[arm].index
        a_slots, b_slots = (incumbent, challenger) if b_gets_challenger else (challenger, incumbent)
        slots = pd.concat(
            [a_slots[~a_slots["row_id"].isin(b_rows)], b_slots[b_slots["row_id"].isin(b_rows)]]
        )
        panel = online.send_panel(world, slots, SCENARIOS["effect"])
        panel = panel[panel["row_id"].isin(sent["row_id"])]
        return panel.groupby(panel["row_id"].map(arm))[["opened", "hit"]].mean()

    one, other = arm_metrics(True), arm_metrics(False)
    pd.testing.assert_series_equal(one["opened"], other["opened"])
    assert not np.allclose(one["hit"], other["hit"])


def test_expected_hit_matches_a_hand_worked_row():
    cohort = pd.DataFrame(
        {"row_id": [0], "list_date": [date(2025, 3, 10)], "registered_line": ["laptop"]}
    )
    slots = pd.DataFrame({"row_id": [0] * 4, "line": ["mouse", "mouse", "bag", "laptop"]})
    month = pd.Period("2025-03", "M")
    rates = pd.DataFrame(
        {"month": [month] * 3, "line": ["mouse", "bag", "laptop"], "rate": [0.01, 0.02, 0.5]}
    )
    # The registered line is excluded and a repeated line counts once.
    expected = online.expected_hits(slots, cohort, pd.DataFrame(), rates)
    assert expected.loc[0] == pytest.approx(1 - 0.99 * 0.98)


def test_five_slot_hit_in_a_randomised_test_rewards_accuracy_not_effect(con, world):
    """With no exposure effect, an A/B on five-slot hits still 'finds' a difference,
    because the lists name lines with different base rates. Any cross-line conversion
    is the unbiased causal metric: it is identical across arms."""
    lifts = {t.metric: t for t in ab_design.true_lifts(con, world, SCENARIOS["null"])}
    assert abs(lifts["five-slot hit"].lift) > 0.05
    assert lifts["any cross-line conversion"].lift == pytest.approx(0.0, abs=1e-12)


def test_negative_control_never_includes_a_slot_line(world, live):
    outcomes = line_outcomes(world.cohort, world.cohort_lines, live, world.items, 0.0)
    outcomes = outcomes.merge(world.cohort[["row_id", "registered_line"]], on="row_id")
    control = outcomes[~outcomes["in_slots"] & (outcomes["line"] != outcomes["registered_line"])]
    slot_lines = live.merge(world.items, on="item_id")[["row_id", "line"]].drop_duplicates()
    assert control.merge(slot_lines, on=["row_id", "line"]).empty


@pytest.mark.parametrize(("p0", "lift", "n"), [(0.05, 0.2, 8158), (0.10, 0.5, 686)])
def test_sample_size_matches_textbook_values(p0, lift, n):
    assert power.required_per_arm(p0, lift) == n


def test_smaller_lifts_need_much_longer_tests():
    table = ab_design.power_table({"hit": 0.06}, opened_per_day=20)
    assert table["hit"].is_monotonic_decreasing
    # Halving the lift roughly quadruples the duration.
    assert table["hit"].iloc[0] > 3.5 * table["hit"].iloc[1]
