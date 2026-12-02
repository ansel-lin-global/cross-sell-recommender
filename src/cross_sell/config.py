"""World configuration and scenarios."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date

# Multiplier on every purchase/registration hazard, by calendar month (Jan..Dec).
# The post-switch months are deliberately busier than the pre-switch average, so a
# plain before/after comparison mistakes seasonality for a recommender effect.
SEASON = (1.0, 0.8, 0.9, 0.95, 1.05, 1.25, 0.9, 1.0, 1.2, 1.1, 1.35, 1.6)

# How much seeing the five recommendation slots multiplies the hazard of a slot's
# line, per unit of complement strength between the registered line and that line.
SCENARIOS = {"effect": 1.5, "null": 0.0}


@dataclass(frozen=True)
class WorldConfig:
    seed: int = 7
    n_users: int = 30_000
    start: date = date(2025, 1, 1)
    days: int = 365
    # The day the challenger recommender replaces the incumbent in emails.
    switch: date = date(2025, 9, 1)
    # Sending is paused in this window (lists are still produced).
    pause: tuple[date, date] = (date(2025, 10, 6), date(2025, 11, 2))
    # Emails go out this many days after a user registers their main product.
    send_lag_days: int = 14
    online_share: float = 0.35
    sessions_per_year: float = 28.0
    open_rate: float = 0.25
    # Lift on the natural hazard of a complement line, per unit of strength.
    complement_lift: float = 4.0
    # 30-day outcome window after the list date.
    window_days: int = 30
    season: tuple[float, ...] = field(default=SEASON)

    def with_scale(self, n_users: int) -> WorldConfig:
        return replace(self, n_users=n_users)
