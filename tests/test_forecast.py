"""Tests for features, baselines, the time split, metrics and the SQLite store."""

import numpy as np
import pandas as pd
import pytest

from forecast import store
from forecast.baselines import persistence, seasonal_naive
from forecast.evaluate import compute_metrics
from forecast.features import MIN_LAG, build_features
from forecast.train import time_split


@pytest.fixture
def frame():
    idx = pd.date_range("2018-12-01", "2020-01-10", freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "wind_generation": rng.uniform(1000, 30000, len(idx)),
        "wind_capacity": np.where(idx < pd.Timestamp("2019-12-30", tz="UTC"), 50000.0, np.nan),
        "windspeed_100m": rng.uniform(0, 15, len(idx)),
        "windspeed_10m": rng.uniform(0, 10, len(idx)),
        "temperature": rng.uniform(-5, 25, len(idx)),
    }, index=idx)


def test_time_split_has_no_overlap_and_is_ordered(frame):
    split = time_split(frame.index)
    tr, va, te = split["train"], split["validation"], split["test"]
    assert len(tr) and len(va) and len(te)
    assert tr.max() < va.min() and va.max() < te.min()
    assert not set(tr) & set(va) and not set(va) & set(te) and not set(tr) & set(te)
    assert len(tr) + len(va) + len(te) == len(frame)


def test_generation_features_never_use_future_or_recent_values(frame):
    """Change every target value from hour t-47 onward: features at t must not move."""
    X, _ = build_features(frame)
    t = frame.index[2000]
    changed = frame.copy()
    changed.loc[changed.index > t - pd.Timedelta(hours=MIN_LAG), "wind_generation"] = -1e9
    X2, _ = build_features(changed)
    gen_cols = [c for c in X.columns if c.startswith(("lag_", "roll_"))]
    pd.testing.assert_series_equal(X.loc[t, gen_cols], X2.loc[t, gen_cols])


def test_lag_values_are_exact(frame):
    X, y = build_features(frame)
    t = frame.index[500]
    for lag in (48, 72, 168):
        assert X.loc[t, f"lag_{lag}"] == pytest.approx(y.iloc[500 - lag], rel=1e-6)
    expected_mean = y.iloc[500 - 48 - 23: 500 - 48 + 1].mean()
    assert X.loc[t, "roll_mean_24"] == pytest.approx(expected_mean, rel=1e-5)


def test_capacity_forward_filled_only(frame):
    X, _ = build_features(frame)
    assert X["wind_capacity"].isna().sum() == 0
    assert (X.loc["2020", "wind_capacity"] == 50000).all()


def test_baselines():
    y = pd.Series(np.arange(400.0), index=pd.date_range("2020-01-01", periods=400, freq="h", tz="UTC"))
    assert persistence(y).iloc[200] == 152.0
    assert seasonal_naive(y).iloc[200] == 32.0
    assert persistence(y).iloc[:48].isna().all()


def test_metrics():
    a = pd.Series([10.0, 20.0, 30.0, np.nan])
    p = pd.Series([12.0, 18.0, 36.0, 5.0])
    c = pd.Series([100.0] * 4)
    m = compute_metrics(a, p, c)
    assert m["mae_mw"] == pytest.approx(10 / 3)
    assert m["rmse_mw"] == pytest.approx(np.sqrt((4 + 4 + 36) / 3))
    assert m["nmae_capacity_pct"] == pytest.approx(100 * (10 / 3) / 100)
    assert m["hours"] == 3


def test_store_roundtrip(tmp_path):
    conn = store.connect(tmp_path / "t.sqlite")
    idx = pd.date_range("2020-01-01", periods=48, freq="h", tz="UTC")
    actual = pd.Series(100.0, index=idx)
    store.save_forecasts(conn, actual, {"m1": actual + 10, "m2": actual - 20})
    out = store.query(conn, store.ERROR_BY_MONTH_SQL)
    assert set(out["model"]) == {"m1", "m2"}
    assert out.set_index("model").loc["m2", "mae_mw"] == 20
