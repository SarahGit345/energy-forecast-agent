"""The hard evaluation: subtle corruption, high-sensitivity detectors, scoring."""

import numpy as np
import pandas as pd
import pytest

from agent import tools
from agent.corrupt import HARD_COLUMNS, corrupt_hard
from agent.graph import LLM_BATCH, build_graph
from eval.evaluate_agent import damaged_cells, match
from tests.conftest import FakeLLM


@pytest.fixture(scope="module")
def clean_hard():
    idx = pd.date_range("2019-01-01", "2019-12-31 23:00", freq="h", tz="UTC")
    rng = np.random.default_rng(7)
    hour = idx.hour.to_numpy()
    return pd.DataFrame({
        "wind_generation": rng.uniform(1000, 40000, len(idx)).round(),
        "solar_generation": np.where((hour >= 6) & (hour <= 17), rng.uniform(100, 20000, len(idx)), 0.0),
        "load": rng.uniform(40000, 75000, len(idx)).round(),
        "windspeed_100m": rng.uniform(1, 15, len(idx)),
        "temperature": rng.uniform(-5, 30, len(idx)),
    }, index=idx)[HARD_COLUMNS]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_hard_corruption_is_subtle_and_logged(clean_hard, seed):
    bad, truth = corrupt_hard(clean_hard, seed)
    for t in truth:
        s, e, col = pd.Timestamp(t["start"]), pd.Timestamp(t["end"]), t["column"]
        if t["type"] == "spike":
            assert 2.5 <= t["factor"] <= 4
            assert bad.loc[s, col] == pytest.approx(clean_hard.loc[s, col] * t["factor"])
        elif t["type"] == "stuck":
            assert 6 <= t["hours"] <= 10 and t["value"] != 0
            assert (bad.loc[s:e, col] == t["value"]).all()
        elif t["type"] == "unit_error":
            np.testing.assert_allclose(bad.loc[s:e, col], clean_hard.loc[s:e, col] / 10)
        elif t["type"] == "duplicate":
            for ts in t["timestamps"]:
                assert (bad.index == pd.Timestamp(ts)).sum() == 2


def test_high_sensitivity_finds_a_short_freeze_that_standard_misses(clean_hard):
    df = clean_hard.copy()
    df.iloc[1000:1008, df.columns.get_loc("load")] = 55555.0  # 8 hours
    assert tools.run_check("find_stuck_values", df, "load", "standard") == []
    found = tools.run_check("find_stuck_values", df, "load", "high")
    assert len(found) == 1 and found[0].hours == 8


def test_context_skips_columns_that_are_often_zero_or_negative(clean_hard):
    df = clean_hard.copy()
    df.iloc[2000:2030, df.columns.get_loc("load")] /= 10
    f = tools.run_check("find_scale_shifts", df, "load", "high")
    assert f and "other columns vs 3 weeks" in f[0].detail
    assert "windspeed_100m" in f[0].detail and "wind_generation" in f[0].detail
    assert "temperature" not in f[0].detail and "solar_generation" not in f[0].detail


def test_match_counts_a_split_detection_once_not_as_false_alarm():
    truth = [{"type": "unit_error", "column": "load", "start": "2019-03-01T00:00:00Z", "end": "2019-03-02T23:00:00Z"}]
    issues = [
        {"issue_type": "unit_error", "column": "load", "start": "2019-03-01T00:00:00Z", "end": "2019-03-01T10:00:00Z"},
        {"issue_type": "unit_error", "column": "load", "start": "2019-03-01T14:00:00Z", "end": "2019-03-02T23:00:00Z"},
        {"issue_type": "unit_error", "column": "load", "start": "2019-06-01T00:00:00Z", "end": "2019-06-01T05:00:00Z"},
    ]
    pairs, missed, false_alarms = match(issues, truth)
    assert pairs == [(0, 0)] and missed == [] and false_alarms == [2]


def test_damaged_cells_ignores_injected_periods():
    idx = pd.date_range("2019-01-01", periods=10, freq="h", tz="UTC")
    clean = pd.DataFrame({"a": np.arange(10.0), "b": np.arange(10.0)}, index=idx)
    cleaned = clean.copy()
    cleaned.iloc[2, 0] = 99.0        # inside the injected problem: not damage
    cleaned.iloc[7, 1] = np.nan      # a good value removed: damage
    cleaned.iloc[8, 0] *= 10         # a good value "fixed": damage
    truth = [{"type": "spike", "column": "a", "start": "2019-01-01T02:00:00Z", "end": "2019-01-01T02:00:00Z"}]
    assert damaged_cells(truth, cleaned, clean) == 2


def test_diagnose_is_sent_in_batches(clean_hard, tmp_path):
    """Many findings are split over several LLM calls (free-tier token limits)."""
    df = clean_hard.iloc[: 24 * 60].copy()  # 60 days: solar is zero every night -> many stuck findings
    llm = FakeLLM()
    state = build_graph(llm, out_dir=tmp_path, name="t", sensitivity="high").invoke({"raw": df})
    n = len([f for f in state["findings"] if not f.flagged])
    assert n > LLM_BATCH
    assert llm.calls.count("Diagnosis") >= -(-n // LLM_BATCH)
