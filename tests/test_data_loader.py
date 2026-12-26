"""Tests for forecast.data_loader, using small hand-made CSVs (no real data needed)."""

import pandas as pd
import pytest

from forecast.data_loader import (
    DataLoaderError,
    load_country,
    pick_generation_columns,
    pick_weather_columns,
)


def write_csvs(tmp_path, gen_rows, wx_rows):
    gen_path = tmp_path / "gen.csv"
    wx_path = tmp_path / "wx.csv"
    pd.DataFrame(gen_rows).to_csv(gen_path, index=False)
    pd.DataFrame(wx_rows).to_csv(wx_path, index=False)
    return gen_path, wx_path


@pytest.fixture
def messy_files(tmp_path):
    """Generation data that is out of order, has a duplicate hour and a missing hour."""
    ts = ["2019-01-01T02:00:00Z", "2019-01-01T00:00:00Z", "2019-01-01T00:00:00Z",
          "2019-01-01T01:00:00Z", "2019-01-01T04:00:00Z"]  # 03:00 missing
    gen = {
        "utc_timestamp": ts,
        "DE_wind_generation_actual": [3.0, 1.0, 99.0, 2.0, 5.0],
        "DE_load_actual_entsoe_transparency": [50.0] * 5,
        "FR_wind_generation_actual": [0.0] * 5,  # other country: must be ignored
    }
    wx_ts = pd.date_range("2019-01-01", periods=6, freq="h", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    wx = {
        "utc_timestamp": wx_ts,
        "DE_windspeed_10m": [4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        "DE_temperature": [1.0] * 6,
    }
    return write_csvs(tmp_path, gen, wx)


def test_merged_index_is_sorted_unique_hourly(messy_files):
    gen_path, wx_path = messy_files
    df = load_country("DE", gen_path, wx_path, verbose=False)

    assert df.index.is_monotonic_increasing
    assert df.index.is_unique
    assert (df.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    assert str(df.index.tz) == "UTC"


def test_duplicates_dropped_keep_first_and_gaps_filled(messy_files):
    gen_path, wx_path = messy_files
    df = load_country("DE", gen_path, wx_path, verbose=False)

    assert df.attrs["duplicates_dropped"] == 1
    assert df.loc["2019-01-01 00:00", "wind_generation"].item() == 1.0  # first one kept
    assert len(df) == 5  # 00:00..04:00, with 03:00 added as a NaN row
    assert df.loc["2019-01-01 03:00"].isna().all(axis=None)


def test_columns_renamed_and_other_countries_ignored(messy_files):
    gen_path, wx_path = messy_files
    df = load_country("DE", gen_path, wx_path, verbose=False)
    assert set(df.columns) == {"wind_generation", "load", "windspeed_10m", "temperature"}


def test_missing_wind_column_gives_clear_error():
    with pytest.raises(DataLoaderError, match="DE_wind_generation_actual"):
        pick_generation_columns(["utc_timestamp", "DE_load_actual_entsoe_transparency"], "DE")


def test_missing_weather_columns_gives_clear_error():
    with pytest.raises(DataLoaderError, match="No weather columns"):
        pick_weather_columns(["utc_timestamp", "FR_temperature"], "DE")


def test_missing_file_gives_clear_error(tmp_path):
    with pytest.raises(DataLoaderError, match="File not found"):
        load_country("DE", tmp_path / "nope.csv", tmp_path / "nope2.csv", verbose=False)
