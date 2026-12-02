"""Synthetic commerce world with a known answer.

The world has three layers:

1. **On-site events** (views, carts, checkouts, purchases) for the minority of users
   who shop online. These train the item-item recommender and drive the offline
   backtest.
2. **Product registrations** for every member, online or not. Most purchases happen
   offline and only show up as a registration. These give per-line base rates.
3. **Email cohorts.** A user who registers a main product receives an email
   ``send_lag_days`` later with five recommendation slots. Each cohort row carries a
   natural 30-day conversion probability per line and a fixed uniform draw, so the
   outcome under *any* list can be computed later with common random numbers.

Seeing the slots (opening the email) multiplies the hazard of a slot's line by
``1 + effect * complement_strength``. With ``effect = 0`` (the ``null`` scenario) the
outcome does not depend on the list or on opening at all.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cross_sell import catalogue as cat
from cross_sell.config import WorldConfig

HOME_SHARE = {"laptop": 0.4, "desktop": 0.15, "phone": 0.35, "tablet": 0.1}
# Daily hazard of registering a second unit in the line just registered.
REREGISTER_HAZARD = 1.5e-3
MISSION_HOME, MISSION_COMPLEMENT = 0.5, 0.35  # remainder: browse by popularity
VIEWS_PER_SESSION = 1.5  # 1 + Poisson(mean)
P_CART, P_CHECKOUT, P_PURCHASE = 0.10, 0.5, 0.6


@dataclass
class World:
    config: WorldConfig
    lines: pd.DataFrame
    complements: pd.DataFrame
    items: pd.DataFrame
    users: pd.DataFrame
    events: pd.DataFrame
    registrations: pd.DataFrame
    cohort: pd.DataFrame
    cohort_lines: pd.DataFrame

    def tables(self) -> dict[str, pd.DataFrame]:
        return {
            "lines": self.lines,
            "complements": self.complements,
            "items": self.items,
            "users": self.users,
            "events": self.events,
            "registrations": self.registrations,
            "cohort": self.cohort,
            "cohort_lines": self.cohort_lines,
        }


def _dates(config: WorldConfig, days: np.ndarray) -> pd.Series:
    return pd.Series(pd.Timestamp(config.start) + pd.to_timedelta(days, unit="D")).dt.date


def _month_index(config: WorldConfig, days: np.ndarray) -> np.ndarray:
    stamps = pd.Timestamp(config.start) + pd.to_timedelta(days, unit="D")
    return np.asarray(stamps.month) - 1


def _users(config: WorldConfig, rng: np.random.Generator) -> pd.DataFrame:
    n = config.n_users
    z = rng.normal(size=n)
    activity = np.exp(0.5 * z - 0.125)
    homes = list(HOME_SHARE)
    home = rng.choice(homes, size=n, p=list(HOME_SHARE.values()))
    online = rng.random(n) < np.clip(config.online_share * activity, 0, 0.9)
    logit = np.log(config.open_rate / (1 - config.open_rate)) + 0.8 * z
    open_propensity = 1 / (1 + np.exp(-logit))
    home_day = rng.integers(0, config.days, size=n)
    return pd.DataFrame(
        {
            "user_id": np.arange(n, dtype=np.int64),
            "home_line": home,
            "activity": activity,
            "online": online,
            "open_propensity": open_propensity,
            "home_day": home_day,
        }
    )


def _events(
    config: WorldConfig, rng: np.random.Generator, users: pd.DataFrame, items: pd.DataFrame
) -> pd.DataFrame:
    names = cat.line_names()
    index = {name: i for i, name in enumerate(names)}
    c = cat.complement_matrix()
    base = cat.lines_frame()["base_hazard"].to_numpy()

    shoppers = users[users["online"]]
    n_sessions = rng.poisson(config.sessions_per_year * shoppers["activity"].to_numpy())
    session_user = np.repeat(shoppers["user_id"].to_numpy(), n_sessions)
    session_home = np.repeat(shoppers["home_line"].map(index).to_numpy(), n_sessions)
    n = len(session_user)

    season = np.asarray(config.season)[_month_index(config, np.arange(config.days))]
    session_day = rng.choice(config.days, size=n, p=season / season.sum())

    # Which line the session is about.
    mission = session_home.copy()
    r = rng.random(n)
    for home in np.unique(session_home):
        probs = c[home] / c[home].sum()
        pick = (
            (session_home == home) & (r >= MISSION_HOME) & (r < MISSION_HOME + MISSION_COMPLEMENT)
        )
        mission[pick] = rng.choice(len(names), size=pick.sum(), p=probs)
    browse = r >= MISSION_HOME + MISSION_COMPLEMENT
    mission[browse] = rng.choice(len(names), size=browse.sum(), p=base / base.sum())

    n_views = 1 + rng.poisson(VIEWS_PER_SESSION, size=n)
    view_user = np.repeat(session_user, n_views)
    view_day = np.repeat(session_day, n_views)
    view_line = np.repeat(mission, n_views)
    view_item = np.empty(len(view_user), dtype=object)
    for line, i in index.items():
        pick = view_line == i
        line_items = items[items["line"] == line]
        view_item[pick] = rng.choice(
            line_items["item_id"].to_numpy(), size=pick.sum(), p=line_items["weight"].to_numpy()
        )

    m = len(view_user)
    cart = rng.random(m) < P_CART
    checkout = cart & (rng.random(m) < P_CHECKOUT)
    purchase = checkout & (rng.random(m) < P_PURCHASE)
    frames = [
        pd.DataFrame(
            {
                "user_id": view_user[mask],
                "item_id": view_item[mask],
                "day": view_day[mask],
                "event_type": kind,
            }
        )
        for kind, mask in (
            ("view", np.ones(m, dtype=bool)),
            ("add_to_cart", cart),
            ("begin_checkout", checkout),
            ("purchase", purchase),
        )
    ]
    events = pd.concat(frames, ignore_index=True)
    events = events.sort_values(["day", "user_id", "item_id", "event_type"], kind="stable")
    events["event_date"] = _dates(config, events["day"].to_numpy()).to_numpy()
    return events[["user_id", "item_id", "event_date", "event_type"]].reset_index(drop=True)


def _registrations(
    config: WorldConfig, rng: np.random.Generator, users: pd.DataFrame
) -> pd.DataFrame:
    """Population registrations: the home registration plus monthly draws per line."""
    names = cat.line_names()
    index = {name: i for i, name in enumerate(names)}
    c = cat.complement_matrix()
    base = cat.lines_frame()["base_hazard"].to_numpy()
    home = users["home_line"].map(index).to_numpy()
    activity = users["activity"].to_numpy()

    month_start = pd.date_range(config.start, periods=12, freq="MS")
    frames = [
        pd.DataFrame(
            {
                "user_id": users["user_id"],
                "line": users["home_line"],
                "day": users["home_day"],
            }
        )
    ]
    for m, first in enumerate(month_start):
        dim = first.days_in_month
        offset = (first - pd.Timestamp(config.start)).days
        hazard = (
            base[None, :]
            * config.season[m]
            * activity[:, None]
            * (1 + config.complement_lift * c[home])
        )
        hazard[np.arange(len(home)), home] = 0.0  # home registration handled above
        p = 1 - np.exp(-dim * hazard)
        who, which = np.nonzero(rng.random(p.shape) < p)
        frames.append(
            pd.DataFrame(
                {
                    "user_id": users["user_id"].to_numpy()[who],
                    "line": np.asarray(names)[which],
                    "day": offset + rng.integers(0, dim, size=len(who)),
                }
            )
        )
    regs = pd.concat(frames, ignore_index=True)
    regs = regs[regs["day"] < config.days].sort_values(["day", "user_id", "line"], kind="stable")
    regs["reg_date"] = _dates(config, regs["day"].to_numpy()).to_numpy()
    return regs[["user_id", "line", "reg_date"]].reset_index(drop=True)


def _cohort(
    config: WorldConfig, rng: np.random.Generator, users: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = cat.line_names()
    index = {name: i for i, name in enumerate(names)}
    c = cat.complement_matrix()
    base = cat.lines_frame()["base_hazard"].to_numpy()

    list_day = users["home_day"].to_numpy() + config.send_lag_days
    keep = list_day < config.days
    members = users[keep].reset_index(drop=True)
    list_day = list_day[keep]
    order = np.lexsort((members["user_id"].to_numpy(), list_day))
    members, list_day = members.iloc[order].reset_index(drop=True), list_day[order]

    list_date = _dates(config, list_day)
    pause_start, pause_end = config.pause
    sent = ~((list_date >= pause_start) & (list_date <= pause_end)).to_numpy()
    opened = sent & (rng.random(len(members)) < members["open_propensity"].to_numpy())
    cohort = pd.DataFrame(
        {
            "row_id": np.arange(len(members), dtype=np.int64),
            "user_id": members["user_id"].to_numpy(),
            "list_date": list_date.to_numpy(),
            "registered_line": members["home_line"].to_numpy(),
            "sent": sent,
            "opened": opened,
        }
    )

    home = members["home_line"].map(index).to_numpy()
    season = np.asarray(config.season)[_month_index(config, list_day)]
    hazard = (
        base[None, :]
        * season[:, None]
        * members["activity"].to_numpy()[:, None]
        * (1 + config.complement_lift * c[home])
    )
    # Every member registers one main product a year (their home registration), so a
    # member who just registered one main line can still buy another for the first time.
    first_time = np.array([HOME_SHARE.get(name, 0.0) / config.days for name in names])
    hazard += first_time[None, :] * members["activity"].to_numpy()[:, None]
    hazard[np.arange(len(home)), home] = REREGISTER_HAZARD
    p_natural = 1 - np.exp(-config.window_days * hazard)
    u = rng.random(p_natural.shape)
    cohort_lines = pd.DataFrame(
        {
            "row_id": np.repeat(cohort["row_id"].to_numpy(), len(names)),
            "line": np.tile(names, len(cohort)),
            "p_natural": p_natural.ravel(),
            "u": u.ravel(),
        }
    )
    return cohort, cohort_lines


def build_world(config: WorldConfig | None = None) -> World:
    config = config or WorldConfig()
    rng = np.random.default_rng(config.seed)
    items = cat.items_frame()
    users = _users(config, rng)
    events = _events(config, rng, users, items)
    registrations = _registrations(config, rng, users)
    cohort, cohort_lines = _cohort(config, rng, users)
    return World(
        config=config,
        lines=cat.lines_frame(),
        complements=cat.complements_frame(),
        items=items,
        users=users.drop(columns="home_day"),
        events=events,
        registrations=registrations,
        cohort=cohort,
        cohort_lines=cohort_lines,
    )


def line_outcomes(
    cohort: pd.DataFrame,
    cohort_lines: pd.DataFrame,
    slots: pd.DataFrame,
    items: pd.DataFrame,
    effect: float,
) -> pd.DataFrame:
    """Per (row, line) conversion within the window, given the slots each row showed.

    ``slots`` has columns ``row_id, slot, item_id``. Rows that were not opened never
    see their slots, so their outcome is the natural one.
    """
    strength = cat.complements_frame().rename(columns={"seed_line": "registered_line"})
    shown = (
        slots.merge(items[["item_id", "line"]], on="item_id")[["row_id", "line"]]
        .drop_duplicates()
        .assign(in_slots=True)
    )
    out = (
        cohort_lines.merge(cohort[["row_id", "registered_line", "opened"]], on="row_id")
        .merge(shown, on=["row_id", "line"], how="left")
        .merge(strength, on=["registered_line", "line"], how="left")
    )
    out["in_slots"] = out["in_slots"].fillna(False).astype(bool)
    out["strength"] = out["strength"].fillna(0.0)
    exposed = out["opened"] & out["in_slots"]
    multiplier = np.where(exposed, 1 + effect * out["strength"], 1.0)
    out["p"] = 1 - (1 - out["p_natural"]) ** multiplier
    out["converted"] = out["u"] < out["p"]
    out = out.sort_values(["row_id", "line"], kind="stable").reset_index(drop=True)
    return out[["row_id", "line", "in_slots", "p", "converted"]]
