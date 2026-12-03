"""Weekly training and daily cross-category serving."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, timedelta

import duckdb
import pandas as pd

from cross_sell import db
from cross_sell.train import TrainParams, train_similarity


@dataclass(frozen=True)
class ServeParams:
    # How deep into a seed's neighbour list to look for other-line candidates.
    candidate_depth: int = 50
    # Shared users a pair needs before it is served (training keeps pairs from 3).
    min_co_users: int = 10


def mondays(start: date, end: date) -> list[date]:
    """Every Monday in [start, end]."""
    first = start + timedelta(days=(7 - start.weekday()) % 7)
    return [first + timedelta(weeks=k) for k in range((end - first).days // 7 + 1)]


def train_weekly(
    con: duckdb.DuckDBPyConnection,
    model_dates: list[date],
    params: TrainParams | None = None,
    table: str = "similarity",
) -> None:
    """Retrain on each model date and store all models in one table."""
    frames = [
        train_similarity(con, d, params).assign(model_date=d) for d in sorted(set(model_dates))
    ]
    con.register("_sim", pd.concat(frames, ignore_index=True))
    con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM _sim")
    con.execute(f"ALTER TABLE {table} ALTER model_date TYPE DATE")
    con.unregister("_sim")


def serve(
    con: duckdb.DuckDBPyConnection, targets: pd.DataFrame, params: ServeParams | None = None
) -> pd.DataFrame:
    """Five slots per target row. ``targets``: row_id, user_id, list_date, registered_line."""
    params = params or ServeParams()
    con.register("_targets", targets)
    con.execute(
        "CREATE OR REPLACE TEMP TABLE targets AS "
        "SELECT row_id, user_id, CAST(list_date AS DATE) AS list_date, registered_line "
        "FROM _targets"
    )
    con.unregister("_targets")
    return db.run_sql(con, "serve", **asdict(params))
