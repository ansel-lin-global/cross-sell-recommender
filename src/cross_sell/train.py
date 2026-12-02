"""Train the item-item similarity table."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date

import duckdb
import pandas as pd

from cross_sell import db


@dataclass(frozen=True)
class TrainParams:
    window_days: int = 90
    max_items_per_user: int = 20
    min_item_users: int = 5
    min_co_users: int = 3
    alpha: float = 0.5
    top_n: int = 50
    daily_caps: bool = True


def train_similarity(
    con: duckdb.DuckDBPyConnection, train_end: date, params: TrainParams | None = None
) -> pd.DataFrame:
    """Neighbours per seed item, using events strictly before ``train_end``."""
    params = params or TrainParams()
    return db.run_sql(con, "train_similarity", train_end=train_end, **asdict(params))
