"""Thin DuckDB layer: runs the SQL in ``sql/`` over the raw CSV files."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SQL_DIR = ROOT / "sql"


def connect(data_dir: str | Path = ROOT / "data") -> duckdb.DuckDBPyConnection:
    data_dir = Path(data_dir)
    con = duckdb.connect()
    con.execute(f"CREATE VIEW users AS SELECT * FROM read_csv_auto('{data_dir / 'users.csv'}')")
    con.execute(f"CREATE VIEW orders AS SELECT * FROM read_csv_auto('{data_dir / 'orders.csv'}')")
    con.execute(f"CREATE TABLE user_metrics AS {(SQL_DIR / 'user_metrics.sql').read_text().rstrip().rstrip(';')}")
    return con


def query(con: duckdb.DuckDBPyConnection, sql_file: str) -> pd.DataFrame:
    return con.execute((SQL_DIR / sql_file).read_text()).df()


def user_metrics(data_dir: str | Path = ROOT / "data") -> pd.DataFrame:
    con = connect(data_dir)
    return con.execute("SELECT * FROM user_metrics").df()
