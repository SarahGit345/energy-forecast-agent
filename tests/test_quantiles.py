"""Tests for the probabilistic forecast helpers (forecast/quantiles.py)."""

import numpy as np
from pytest import approx
import pandas as pd

from forecast import store
from forecast.quantiles import conformal_offset, interval_metrics, pinball_loss, sort_quantiles


def test_pinball_loss_weights_misses_by_quantile():
    # Actual 100, forecast 90: an under-forecast of 10 MW.
    assert pinball_loss(np.array([100.0]), np.array([90.0]), 0.9) == approx(9.0)  # P90 should be high: costly
    assert pinball_loss(np.array([100.0]), np.array([90.0]), 0.1) == approx(1.0)  # P10 is meant to be low: cheap
    assert pinball_loss(np.array([100.0]), np.array([110.0]), 0.9) == approx(1.0) # over-forecast at P90: cheap
    # At q = 0.5 the pinball loss is half the absolute error.
    assert pinball_loss(np.array([0.0, 10.0]), np.array([4.0, 4.0]), 0.5) == approx(2.5)


def test_sort_quantiles_removes_crossing():
    out = sort_quantiles(np.array([[5.0, 3.0, 9.0], [1.0, 2.0, 0.5]]))
    assert (np.diff(out, axis=1) >= 0).all()


def test_conformal_offset_reaches_target_coverage():
    rng = np.random.default_rng(1)
    actual = rng.normal(0, 10, 5000)
    low, high = np.full(5000, -2.0), np.full(5000, 2.0)      # far too narrow
    off = conformal_offset(actual, low, high, coverage=0.8)
    assert off > 0
    inside = np.mean((actual >= low - off) & (actual <= high + off))
    assert 0.79 <= inside <= 0.82
    # A band that is too wide gets narrowed (negative offset).
    assert conformal_offset(actual, np.full(5000, -50.0), np.full(5000, 50.0)) < 0


def test_interval_metrics_counts_coverage_and_skips_missing():
    a = pd.Series([1.0, 5.0, 9.0, np.nan])
    lo, mid, hi = pd.Series([0.0] * 4), pd.Series([4.0] * 4), pd.Series([6.0] * 4)
    m = interval_metrics(a, lo, mid, hi)
    assert m["hours"] == 3
    assert round(m["coverage_pct"], 1) == 66.7          # 1 and 5 inside, 9 above
    assert m["width_mw"] == 6.0
    assert round(m["above_p90_pct"], 1) == 33.3 and m["below_p10_pct"] == 0.0


def test_interval_tables_round_trip(tmp_path):
    conn = store.connect(tmp_path / "t.sqlite")
    idx = pd.date_range("2020-01-01", periods=3, freq="h", tz="UTC")
    frame = pd.DataFrame({"actual": [5.0, 15.0, np.nan], "m_p10": [0.0, 0.0, 0.0],
                          "m_p50": [5.0, 5.0, 5.0], "m_p90": [10.0, 10.0, 10.0]}, index=idx)
    assert store.save_intervals(conn, frame, ["m"]) == 3
    cov = store.query(conn, store.INTERVAL_COVERAGE_BY_MONTH_SQL)
    assert cov.loc[0, "coverage_pct"] == 50.0          # 5 inside, 15 outside, NaN skipped
    conn.close()
