"""Tests for agent.corrupt: every logged change is really in the data, and nothing else changed."""

import numpy as np
import pandas as pd
import pytest

from agent.corrupt import COLUMNS, corrupt, load_csv, save_csv


@pytest.fixture(scope="module")
def clean():
    idx = pd.date_range("2019-01-01", "2019-12-31 23:00", freq="h", tz="UTC")
    rng = np.random.default_rng(1)
    return pd.DataFrame({
        "wind_generation": rng.uniform(1000, 40000, len(idx)).round(),
        "load": rng.uniform(40000, 75000, len(idx)).round(),
        "windspeed_100m": rng.uniform(1, 15, len(idx)),
        "temperature": rng.uniform(-5, 30, len(idx)),
    }, index=idx)[COLUMNS]


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_each_logged_change_is_present(clean, seed):
    bad, truth = corrupt(clean, seed)
    types = {t["type"] for t in truth}
    assert {"spike", "stuck", "missing_block", "duplicate"} <= types

    for t in truth:
        s, e, col = pd.Timestamp(t["start"]), pd.Timestamp(t["end"]), t["column"]
        if t["type"] == "duplicate":
            for ts in t["timestamps"]:
                assert (bad.index == pd.Timestamp(ts)).sum() == 2
        elif t["type"] == "missing_block" and t["mode"] == "rows_removed":
            assert len(bad.loc[s:e]) == 0
        elif t["type"] == "missing_block":
            assert bad.loc[s:e, col].isna().all()
        elif t["type"] == "spike":
            assert bad.loc[s, col] == pytest.approx(clean.loc[s, col] * t["factor"])
        elif t["type"] == "unit_error":
            np.testing.assert_allclose(bad.loc[s:e, col], clean.loc[s:e, col] / 1000)
        elif t["type"] == "stuck":
            assert bad.loc[s:e, col].nunique() == 1 and t["hours"] >= 12
        elif t["type"] == "negative":
            assert (bad.loc[s:e, col] < 0).all()


def test_untouched_cells_are_unchanged(clean):
    bad, truth = corrupt(clean, seed=7)
    touched = pd.DataFrame(False, index=clean.index, columns=clean.columns)
    for t in truth:
        if t["type"] == "duplicate":
            continue
        cols = clean.columns if t["column"] is None else [t["column"]]
        touched.loc[t["start"]:t["end"], cols] = True
    dedup = bad[~bad.index.duplicated()]
    common = dedup.index
    same = dedup.loc[common] == clean.loc[common]
    assert (same | touched.loc[common]).all().all()


def test_problems_do_not_overlap(clean):
    _, truth = corrupt(clean, seed=3)
    windows = sorted((pd.Timestamp(t["start"]), pd.Timestamp(t["end"]))
                     for t in truth if t["type"] != "duplicate")
    for (s1, e1), (s2, e2) in zip(windows, windows[1:]):
        assert e1 < s2


def test_csv_roundtrip(clean, tmp_path):
    bad, _ = corrupt(clean, seed=2)
    save_csv(bad, tmp_path / "x.csv")
    back = load_csv(tmp_path / "x.csv")
    assert len(back) == len(bad) and str(back.index.tz) == "UTC"
