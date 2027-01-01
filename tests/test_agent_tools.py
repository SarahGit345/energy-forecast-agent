"""Each whitelisted tool on small hand-made frames."""

import numpy as np
import pandas as pd

from agent import tools
from agent.schemas import CleaningStep


def kinds(findings):
    return sorted((f.kind, f.column) for f in findings)


def test_clean_data_has_no_findings_except_negative_temperature(clean):
    found = tools.run_all_checks(clean)
    assert kinds(found) == [("often_negative", "temperature")]


def test_find_missing(dirty):
    found = tools.find_missing(dirty)
    gap = [f for f in found if f.kind == "index_gap"][0]
    assert (gap.start, gap.end, gap.hours) == ("2019-01-22T00:00:00Z", "2019-01-22T23:00:00Z", 24)
    nan = [f for f in found if f.kind == "nan_run"][0]
    assert (nan.column, nan.hours) == ("windspeed_100m", 3)


def test_find_duplicates(dirty, clean):
    found = tools.find_duplicates(dirty)
    assert len(found) == 1 and found[0].start == "2019-01-25T12:00:00Z" and "identical" in found[0].detail
    assert tools.find_duplicates(clean) == []


def test_find_outliers(dirty):
    found = tools.find_outliers(dirty, "wind_generation")
    assert [(f.start, f.hours) for f in found] == [("2019-01-05T10:00:00Z", 1)]


def test_find_scale_shifts(dirty):
    found = tools.find_scale_shifts(dirty, "load")
    assert len(found) == 1
    f = found[0]
    assert (f.start, f.end) == ("2019-01-15T00:00:00Z", "2019-01-16T23:00:00Z")
    assert "multiplying by 1000" in f.detail
    assert tools.find_scale_shifts(dirty, "temperature") == []  # not applicable


def test_find_stuck_values(dirty):
    found = tools.find_stuck_values(dirty, "load")
    assert [(f.start, f.hours) for f in found] == [("2019-01-11T00:00:00Z", 20)]
    assert tools.find_stuck_values(dirty, "load", min_run=21) == []


def test_find_negative(dirty):
    found = tools.find_negative(dirty, "wind_generation")
    assert [(f.kind, f.start, f.hours) for f in found] == [("negative", "2019-01-08T00:00:00Z", 4)]
    temp = tools.find_negative(dirty, "temperature")
    assert len(temp) == 1 and temp[0].kind == "often_negative" and temp[0].suggested_type is None


def step(action, column=None, start=None, end=None, factor=None):
    return CleaningStep(issue_id="I1", action=action, column=column, start=start, end=end, factor=factor)


def test_apply_never_modifies_input(dirty):
    before = dirty.copy()
    tools.apply_cleaning(dirty, step("drop_duplicates"))
    tools.apply_cleaning(dirty.iloc[:100], step("clip_negative", "wind_generation", "2019-01-01", "2019-01-03"))
    pd.testing.assert_frame_equal(dirty, before)


def test_drop_duplicates_then_other_steps(dirty):
    _, log = tools.apply_cleaning(dirty, step("clip_negative", "wind_generation", "2019-01-08", "2019-01-09"))
    assert log.status == "failed" and "drop_duplicates first" in log.message
    out, log = tools.apply_cleaning(dirty, step("drop_duplicates"))
    assert log.status == "applied" and out.index.is_unique


def test_interpolate_refuses_long_gaps(dirty):
    df, _ = tools.apply_cleaning(dirty, step("drop_duplicates"))
    out, log = tools.apply_cleaning(df, step("interpolate_gap", None, "2019-01-22T00:00:00Z", "2019-01-22T23:00:00Z"))
    assert log.status == "skipped" and "must not be invented" in log.message
    pd.testing.assert_frame_equal(out, df)


def test_interpolate_short_gap_and_mark_long_gap(dirty):
    df, _ = tools.apply_cleaning(dirty, step("drop_duplicates"))
    df, log = tools.apply_cleaning(df, step("interpolate_gap", "windspeed_100m", "2019-01-19T05:00:00Z", "2019-01-19T07:00:00Z"))
    assert log.status == "applied" and df["windspeed_100m"].loc["2019-01-19"].notna().all()
    df, log = tools.apply_cleaning(df, step("mark_gap", None, "2019-01-22T00:00:00Z", "2019-01-22T23:00:00Z"))
    assert log.status == "applied"
    assert df.index.is_unique and len(df) == 24 * 30  # missing rows were inserted
    assert df.loc["2019-01-22", "flag_load"].all() and df.loc["2019-01-22", "load"].isna().all()


def test_spike_negative_rescale_null(dirty, clean):
    df, _ = tools.apply_cleaning(dirty, step("drop_duplicates"))
    df, _ = tools.apply_cleaning(df, step("replace_spikes", "wind_generation", "2019-01-05T10:00:00Z", "2019-01-05T10:00:00Z"))
    assert abs(df.loc["2019-01-05 10:00", "wind_generation"] - clean.loc["2019-01-05 10:00", "wind_generation"]) < 1500
    df, _ = tools.apply_cleaning(df, step("clip_negative", "wind_generation", "2019-01-08T00:00:00Z", "2019-01-08T03:00:00Z"))
    assert (df["wind_generation"] >= 0).all()
    df, _ = tools.apply_cleaning(df, step("rescale_period", "load", "2019-01-15T00:00:00Z", "2019-01-16T23:00:00Z", 1000))
    np.testing.assert_allclose(df.loc["2019-01-15", "load"], clean.loc["2019-01-15", "load"])
    df, _ = tools.apply_cleaning(df, step("null_period", "load", "2019-01-11T00:00:00Z", "2019-01-11T19:00:00Z"))
    assert df.loc["2019-01-11 00:00":"2019-01-11 19:00", "load"].isna().all()
    assert df.loc["2019-01-11 00:00":"2019-01-11 19:00", "flag_load"].all()


def test_apply_refuses_bad_requests(clean):
    for bad in [step("rescale_period", "load", "2019-01-02", "2019-01-03", None),
                step("rescale_period", "load", "2019-01-02", "2019-01-03", -5),
                step("clip_negative", "no_such_column", "2019-01-02", "2019-01-03"),
                step("clip_negative", "load", "2019-01-05", "2019-01-02")]:
        out, log = tools.apply_cleaning(clean, bad)
        assert log.status == "failed", bad
        pd.testing.assert_frame_equal(out, clean)
    _, log = tools.apply_cleaning(clean, step("replace_spikes", "load", "2019-01-02", "2019-01-03"))
    assert log.status == "skipped"


def test_plot_and_patterns(clean, tmp_path):
    p = tools.plot(clean, "load", "2019-01-02", "2019-01-05", tmp_path / "c.png", before=clean)
    assert p.exists() and p.stat().st_size > 0
    pat = tools.describe_patterns(clean)
    assert "wind_generation vs windspeed_100m" in pat["correlation"]
    assert pat["correlation"]["wind_generation vs windspeed_100m"] > 0.9


def _absent_hour_inside_long_gap():
    """Hour 03 is absent. wind: 1-hour gap. load: empty 01-02 and 04-09, so with 03 one 9-hour gap."""
    idx = pd.date_range("2019-01-01", periods=12, freq="h", tz="UTC").delete(3)
    wind = [10, 20, 30, 50, 60, np.nan, np.nan, 90, 100, 110, 120]
    load = [100] + [np.nan] * 8 + [200, 210]
    return pd.DataFrame({"wind_generation": wind, "load": load}, index=idx, dtype=float)


def test_find_missing_counts_an_absent_hour_inside_a_nan_run():
    found = tools.find_missing(_absent_hour_inside_long_gap())
    runs = [(f.kind, f.column, f.start[11:13], f.end[11:13], f.hours) for f in found]
    assert runs == [
        ("index_gap", None, "03", "03", 1),
        ("nan_run", "wind_generation", "06", "07", 2),  # the absent hour alone is left to index_gap
        ("nan_run", "load", "01", "09", 9),             # one 9-hour gap, hours == span, not 8
    ]


def test_interpolate_never_fills_an_absent_hour_inside_a_long_gap():
    df = _absent_hour_inside_long_gap()
    out, log = tools.apply_cleaning(df, step("interpolate_gap", None, "2019-01-01T03:00:00Z", "2019-01-01T03:00:00Z"))
    assert log.status == "applied" and "9 h in load" in log.message
    assert out.loc["2019-01-01 03:00", "wind_generation"] == 40   # short gap: filled
    assert np.isnan(out.loc["2019-01-01 03:00", "load"])          # part of a 9-hour gap: left empty

    only_load = step("interpolate_gap", "load", "2019-01-01T03:00:00Z", "2019-01-01T03:00:00Z")
    out, log = tools.apply_cleaning(df, only_load)
    assert log.status == "skipped" and "must not be invented" in log.message
