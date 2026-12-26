"""Tiny SQLite layer: one table of hourly forecasts, one table of metrics.

SQLite is a full SQL database stored in one file, built into Python
(`sqlite3`), so no server is needed.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DB_PATH = Path("data/processed/forecasts.sqlite")

SCHEMA = """
CREATE TABLE IF NOT EXISTS forecasts (
    utc_timestamp TEXT NOT NULL,   -- ISO 8601, UTC
    model         TEXT NOT NULL,   -- xgboost | persistence | seasonal_naive
    actual_mw     REAL,
    forecast_mw   REAL,
    PRIMARY KEY (utc_timestamp, model)
);
CREATE TABLE IF NOT EXISTS metrics (
    model              TEXT NOT NULL,
    split              TEXT NOT NULL,  -- validation | test
    mae_mw             REAL,
    rmse_mw            REAL,
    nmae_capacity_pct  REAL,           -- MAE / mean installed capacity * 100
    nmae_mean_pct      REAL,           -- MAE / mean actual generation * 100
    created_at         TEXT,
    PRIMARY KEY (model, split)
);
CREATE TABLE IF NOT EXISTS forecast_intervals (
    utc_timestamp TEXT NOT NULL,   -- ISO 8601, UTC
    model         TEXT NOT NULL,   -- xgboost | xgboost_no_weather | persistence
    actual_mw     REAL,
    p10_mw        REAL,            -- 10% of hours should fall below this
    p50_mw        REAL,            -- median forecast
    p90_mw        REAL,            -- 90% of hours should fall below this
    PRIMARY KEY (utc_timestamp, model)
);
CREATE TABLE IF NOT EXISTS interval_metrics (
    model         TEXT NOT NULL,
    split         TEXT NOT NULL,
    coverage_pct  REAL,            -- share of hours inside P10-P90 (target 80)
    width_mw      REAL,            -- average P90 - P10
    pinball_mw    REAL,            -- quantile loss averaged over P10/P50/P90
    hours         INTEGER,
    PRIMARY KEY (model, split)
);
"""


def connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    return conn


def save_forecasts(conn: sqlite3.Connection, actual: pd.Series, forecasts: dict[str, pd.Series]) -> int:
    """Insert (or replace) one row per timestamp per model. Returns rows written."""
    rows = []
    for model, pred in forecasts.items():
        for ts, a, f in zip(actual.index, actual.to_numpy(), pred.reindex(actual.index).to_numpy()):
            rows.append((ts.strftime("%Y-%m-%dT%H:%M:%SZ"), model,
                         None if pd.isna(a) else float(a), None if pd.isna(f) else float(f)))
    conn.executemany("INSERT OR REPLACE INTO forecasts VALUES (?, ?, ?, ?)", rows)
    conn.commit()
    return len(rows)


def save_metrics(conn: sqlite3.Connection, metrics: pd.DataFrame, split: str) -> None:
    """metrics: index = model name, columns = mae_mw, rmse_mw, nmae_capacity_pct, nmae_mean_pct."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = [(model, split, float(r.mae_mw), float(r.rmse_mw),
             float(r.nmae_capacity_pct), float(r.nmae_mean_pct), now)
            for model, r in metrics.iterrows()]
    conn.executemany("INSERT OR REPLACE INTO metrics VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    conn.commit()


def save_intervals(conn: sqlite3.Connection, frame: pd.DataFrame, models: list[str]) -> int:
    """frame: index = timestamps, columns actual and <model>_p10/_p50/_p90."""
    def num(x):
        return None if pd.isna(x) else float(x)
    rows = []
    for model in models:
        for ts, r in frame.iterrows():
            rows.append((ts.strftime("%Y-%m-%dT%H:%M:%SZ"), model, num(r["actual"]),
                         num(r[f"{model}_p10"]), num(r[f"{model}_p50"]), num(r[f"{model}_p90"])))
    conn.executemany("INSERT OR REPLACE INTO forecast_intervals VALUES (?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    return len(rows)


def save_interval_metrics(conn: sqlite3.Connection, table: pd.DataFrame) -> None:
    rows = [(r.model, r.split, float(r.coverage_pct), float(r.width_mw), float(r.pinball_mw), int(r.hours))
            for r in table.itertuples()]
    conn.executemany("INSERT OR REPLACE INTO interval_metrics VALUES (?, ?, ?, ?, ?, ?)", rows)
    conn.commit()


def query(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn, params=params)


# The example query shown in the README.
ERROR_BY_MONTH_SQL = """
SELECT substr(utc_timestamp, 1, 7)               AS month,
       model,
       ROUND(AVG(ABS(forecast_mw - actual_mw)), 0) AS mae_mw,
       COUNT(*)                                   AS hours
FROM forecasts
WHERE actual_mw IS NOT NULL AND forecast_mw IS NOT NULL
GROUP BY month, model
ORDER BY month, mae_mw;
"""


# How often each model's range missed, by month (used in the README).
INTERVAL_COVERAGE_BY_MONTH_SQL = """
SELECT substr(utc_timestamp, 1, 7)                                    AS month,
       model,
       ROUND(100.0 * AVG(actual_mw BETWEEN p10_mw AND p90_mw), 1)     AS coverage_pct,
       ROUND(AVG(p90_mw - p10_mw), 0)                                 AS width_mw
FROM forecast_intervals
WHERE actual_mw IS NOT NULL
GROUP BY month, model
ORDER BY month, model;
"""
