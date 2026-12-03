"""Pre-registered decision rule for the switch.

Both systems fill the same five slots and can be swapped back at any time, and the
challenger is already live, so a wrong choice is cheap. The rule, written before
looking at results: **keep the challenger unless the evidence shows it is worse.**
It is not required to prove the challenger better. "Worse" means any of:

- the open-rate guardrail fell: the post-switch interval lies entirely below the
  pre-switch interval;
- the DiD's upper bound is below 1 (seeing the challenger helps less than seeing the
  incumbent did);
- the head-to-head upper bound is below 1 (the challenger's lists are less accurate,
  after base rates).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from cross_sell.did import Estimate
from cross_sell.head_to_head import HeadToHead


@dataclass(frozen=True)
class Check:
    question: str
    evidence: str
    worse: bool


def decide(open_rates: pd.DataFrame, did: Estimate, h2h: HeadToHead) -> tuple[str, list[Check]]:
    before, after = open_rates.loc[False], open_rates.loc[True]
    checks = [
        Check(
            "Did the rollout break the email?",
            f"open rate {before['mean']:.1%} -> {after['mean']:.1%}",
            bool(after["hi"] < before["lo"]),
        ),
        Check(
            "Does seeing the challenger help less?",
            f"DiD {did.ratio:.2f} ({did.lo:.2f}-{did.hi:.2f})",
            did.hi < 1,
        ),
        Check(
            "Are the challenger's lists less accurate?",
            f"head-to-head {h2h.lift_ratio:.2f} ({h2h.lo:.2f}-{h2h.hi:.2f})",
            h2h.hi < 1,
        ),
    ]
    decision = (
        "roll back to the incumbent" if any(c.worse for c in checks) else "keep the challenger"
    )
    return decision, checks
