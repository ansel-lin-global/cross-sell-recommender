"""Local DuckDB stand-in for the warehouse."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

import duckdb
import pandas as pd

from cross_sell.world import World


def connect(path: str | Path = ":memory:") -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(path))


def load_world(con: duckdb.DuckDBPyConnection, world: World) -> None:
    """Write every world table, replacing any existing one."""
    for name, frame in world.tables().items():
        con.register("_frame", frame)
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _frame")
        con.unregister("_frame")
    con.execute("ALTER TABLE events ALTER event_date TYPE DATE")
    con.execute("ALTER TABLE registrations ALTER reg_date TYPE DATE")
    con.execute("ALTER TABLE cohort ALTER list_date TYPE DATE")


def sql(name: str) -> str:
    return files("cross_sell.sql").joinpath(f"{name}.sql").read_text()


def run_sql(con: duckdb.DuckDBPyConnection, name: str, **params: object) -> pd.DataFrame:
    """Run a packaged SQL file with named ``$param`` parameters."""
    return con.execute(sql(name), params or None).df()
