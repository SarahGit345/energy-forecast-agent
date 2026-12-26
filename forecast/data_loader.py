"""Load the OPSD generation and weather CSVs for one country and merge them.

Run:  python -m forecast.data_loader            (default country DE)
      python -m forecast.data_loader --country FR

What it does:
1. Reads only the header of each CSV first, so we can see which columns exist
   before loading ~100 MB of data (column names differ between OPSD versions).
2. Picks the columns for one country: wind generation (target), load, and
   wind capacity if present, plus every weather column for that country.
3. Renames them to short, country-free names (e.g. DE_wind_generation_actual
   -> wind_generation) so the rest of the code works for any country.
4. Merges on the UTC timestamp, then makes the index a clean hourly index:
   sorted, no duplicate timestamps, and one row for every hour (missing hours
   become NaN rows). This matters later: shift(48) only means "48 hours ago"
   if there is exactly one row per hour.
5. Prints basic facts: date ranges, row counts, missing values, duplicates.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
GENERATION_FILE = RAW_DIR / "time_series_60min_singleindex.csv"
# Weather comes from Open-Meteo (see forecast/weather_download.py), because the
# OPSD weather package has no wind speed after 2016.
WEATHER_FILE = RAW_DIR / "weather_openmeteo_{country}.csv"
PROCESSED_FILE = Path("data/processed/merged_{country}.parquet")

TIMESTAMP_COL = "utc_timestamp"


class DataLoaderError(Exception):
    """Raised when a file or an expected column is missing."""


# ---------------------------------------------------------------------------
# Column selection
# ---------------------------------------------------------------------------

def read_header(path: Path) -> list[str]:
    """Return the column names of a CSV without loading its rows."""
    if not path.exists():
        raise DataLoaderError(
            f"File not found: {path}\n"
            "Download it from Open Power System Data (https://data.open-power-system-data.org/) "
            f"and put it in {path.parent}/"
        )
    return list(pd.read_csv(path, nrows=0).columns)


def pick_generation_columns(columns: list[str], country: str) -> dict[str, str]:
    """Choose the generation-file columns for one country.

    Returns a mapping {original_name: short_name}. Wind generation is required;
    load and wind capacity are used if they exist.
    """
    c = country.upper()
    if TIMESTAMP_COL not in columns:
        raise DataLoaderError(f"Generation file has no '{TIMESTAMP_COL}' column.")

    wind = f"{c}_wind_generation_actual"
    if wind not in columns:
        found = [col for col in columns if col.startswith(f"{c}_") and "wind" in col]
        raise DataLoaderError(
            f"Expected column '{wind}' not found in generation file.\n"
            f"Wind-related columns for {c}: {found or 'none'}"
        )
    mapping = {wind: "wind_generation"}

    # Load: prefer the ENTSO-E transparency series, else any '<C>_load_actual*'.
    load_candidates = [col for col in columns if col.startswith(f"{c}_load_actual")]
    preferred = f"{c}_load_actual_entsoe_transparency"
    if preferred in columns:
        mapping[preferred] = "load"
    elif load_candidates:
        mapping[load_candidates[0]] = "load"
    else:
        print(f"Warning: no load column found for {c}; continuing without load.")

    capacity = f"{c}_wind_capacity"
    if capacity in columns:
        mapping[capacity] = "wind_capacity"

    return mapping


def pick_weather_columns(columns: list[str], country: str) -> dict[str, str]:
    """Choose all weather columns for one country, e.g. DE_windspeed_10m -> windspeed_10m."""
    c = country.upper()
    if TIMESTAMP_COL not in columns:
        raise DataLoaderError(f"Weather file has no '{TIMESTAMP_COL}' column.")

    mapping = {col: col[len(c) + 1:] for col in columns if col.startswith(f"{c}_")}
    if not mapping:
        raise DataLoaderError(f"No weather columns starting with '{c}_' found in weather file.")
    if not any("wind" in short for short in mapping.values()):
        raise DataLoaderError(
            f"No wind speed column for {c} in weather file. Found: {list(mapping)}"
        )
    return mapping


# ---------------------------------------------------------------------------
# Loading and merging
# ---------------------------------------------------------------------------

def load_csv(path: Path, mapping: dict[str, str]) -> pd.DataFrame:
    """Load only the chosen columns, parse the UTC timestamp, rename columns."""
    df = pd.read_csv(path, usecols=[TIMESTAMP_COL, *mapping])
    df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL], utc=True)
    return df.rename(columns=mapping).set_index(TIMESTAMP_COL)


def make_hourly_index(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Sort, drop duplicate timestamps (keep first), and fill in missing hours as NaN rows.

    Returns the cleaned frame and the number of duplicate timestamps dropped.
    """
    df = df.sort_index()
    duplicated = df.index.duplicated(keep="first")
    df = df[~duplicated]
    df = df.asfreq("h")  # one row per hour; absent hours become all-NaN rows
    return df, int(duplicated.sum())


def merge_generation_weather(gen: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Inner-join on timestamp: keep only hours present in BOTH sources.

    We need both the target and the weather to train, so hours outside the
    overlap are of no use to the model.
    """
    return gen.join(weather, how="inner")


def load_country(
    country: str = "DE",
    generation_file: Path = GENERATION_FILE,
    weather_file: Path | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Full pipeline: pick columns, load both files, merge, clean the index."""
    if weather_file is None:
        weather_file = Path(str(WEATHER_FILE).format(country=country.upper()))
    gen_map = pick_generation_columns(read_header(generation_file), country)
    wx_map = pick_weather_columns(read_header(weather_file), country)

    if verbose:
        print(f"Generation columns used: {gen_map}")
        print(f"Weather columns used:    {wx_map}\n")

    gen = load_csv(generation_file, gen_map)
    weather = load_csv(weather_file, wx_map)

    if verbose:
        for name, df in [("Generation", gen), ("Weather", weather)]:
            print(
                f"{name:<10} {df.index.min()}  ->  {df.index.max()}   "
                f"rows={len(df):,}  duplicate timestamps={int(df.index.duplicated().sum())}"
            )
        print()

    merged = merge_generation_weather(gen, weather)
    merged, n_dupes = make_hourly_index(merged)
    merged.attrs["duplicates_dropped"] = n_dupes
    return merged


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def basic_facts(df: pd.DataFrame) -> dict:
    """Facts we always want to see before modelling."""
    expected_hours = pd.date_range(df.index.min(), df.index.max(), freq="h")
    all_nan_rows = int(df.isna().all(axis=1).sum())
    return {
        "start": df.index.min(),
        "end": df.index.max(),
        "rows": len(df),
        "expected_hourly_rows": len(expected_hours),
        "hours_with_no_data": all_nan_rows,
        "duplicates_dropped": df.attrs.get("duplicates_dropped", 0),
        "missing_per_column": df.isna().sum(),
    }


def print_facts(df: pd.DataFrame) -> None:
    facts = basic_facts(df)
    print("=== Merged dataset ===")
    print(f"Date range:            {facts['start']}  ->  {facts['end']}")
    print(f"Rows:                  {facts['rows']:,}  (expected hourly: {facts['expected_hourly_rows']:,})")
    print(f"Hours with no data:    {facts['hours_with_no_data']:,}")
    print(f"Duplicate timestamps:  {facts['duplicates_dropped']} (dropped, kept first)")
    print("\nMissing values per column:")
    missing = facts["missing_per_column"]
    pct = (missing / facts["rows"] * 100).round(2)
    print(pd.DataFrame({"missing": missing, "pct": pct}).to_string())
    print("\nSample rows:")
    print(df.head().to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--country", default="DE", help="Two-letter country code (default DE)")
    args = parser.parse_args()

    try:
        df = load_country(args.country)
    except DataLoaderError as err:
        raise SystemExit(f"ERROR: {err}")

    print_facts(df)

    out = Path(str(PROCESSED_FILE).format(country=args.country.upper()))
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    print(f"\nSaved merged data to {out}")


if __name__ == "__main__":
    main()
