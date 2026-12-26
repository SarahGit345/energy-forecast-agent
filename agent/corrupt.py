"""Make corrupted copies of a clean dataset, with an exact log of every change.

Run:  python -m agent.corrupt

Why: to measure the data agent we need data where we KNOW the right answer.
We take a clean year (2019 has no missing values), break it in known ways,
and save a "ground truth" JSON next to each file. Step 5 compares what the
agent finds against this log.

Problems injected (counts are random per file, positions never overlap):
- missing_block  1-48 hours removed: either whole rows (a gap in the time
                 index) or one column set to NaN
- spike          one hour multiplied by 5-20 (on an hour at or above the
                 median, so the result is physically impossible, not just high)
- duplicate      2-6 timestamps that appear twice
- unit_error     one column divided by 1000 for 1-7 days (MW written as GW)
- stuck          one column frozen at the same value for 12-48 hours
- negative       wind generation made negative for 1-6 hours

Outputs: data/synthetic/clean_base.csv, corrupt_01.csv .. corrupt_10.csv and
corrupt_XX_truth.json.

HARD set (python -m agent.corrupt --hard -> data/synthetic/hard/):
subtle problems that the standard detectors are not set to catch, in data that
also contains SOLAR generation (zero every night, which looks like a frozen
sensor). Real calm days and wind ramps are left as they are: they are the
decoys. Injected:
- spike          one hour multiplied by only 2.5-4
- stuck          a value frozen for only 6-10 hours (never a zero)
- unit_error     one column divided by 10 for 1-3 days (a decimal-point slip)
- missing_block  and duplicate, as in the standard set
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MERGED_FILE = Path("data/processed/merged_DE.parquet")
OUT_DIR = Path("data/synthetic")
YEAR = "2019"
COLUMNS = ["wind_generation", "load", "windspeed_100m", "temperature"]
TS_FMT = "%Y-%m-%dT%H:%M:%SZ"
BUFFER_HOURS = 72  # keep problems at least 3 days apart so each one is unambiguous


def iso(ts: pd.Timestamp) -> str:
    return ts.strftime(TS_FMT)


class Placer:
    """Picks random time windows that do not overlap earlier ones."""

    def __init__(self, index: pd.DatetimeIndex, rng: np.random.Generator):
        self.index, self.rng, self.used = index, rng, []

    def take(self, hours: int) -> tuple[int, int]:
        for _ in range(1000):
            start = int(self.rng.integers(BUFFER_HOURS, len(self.index) - hours - BUFFER_HOURS))
            end = start + hours - 1
            if all(end + BUFFER_HOURS < s or start > e + BUFFER_HOURS for s, e in self.used):
                self.used.append((start, end))
                return start, end
        raise RuntimeError("Could not place a non-overlapping window")


def corrupt(clean: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, list[dict]]:
    """Return a corrupted copy of `clean` and the ground-truth list of changes."""
    rng = np.random.default_rng(seed)
    df = clean.copy()
    idx = df.index
    place = Placer(idx, rng)
    truth: list[dict] = []

    def log(kind, column, s, e, **extra):
        truth.append({"type": kind, "column": column, "start": iso(idx[s]), "end": iso(idx[e]),
                      "hours": e - s + 1, **extra})

    # --- value problems first (the index is still complete here) ---
    for _ in range(rng.integers(1, 4)):  # spikes
        col = str(rng.choice(["wind_generation", "load"]))
        for _ in range(100):
            s, _e = place.take(1)
            if df[col].iloc[s] >= df[col].median():
                break
            place.used.pop()
        factor = float(np.round(rng.uniform(5, 20), 1))
        log("spike", col, s, s, factor=factor, original=float(df[col].iloc[s]))
        df.iloc[s, df.columns.get_loc(col)] *= factor

    if rng.random() < 0.7:  # unit error
        col = str(rng.choice(["wind_generation", "load"]))
        s, e = place.take(int(rng.integers(24, 169)))
        df.iloc[s:e + 1, df.columns.get_loc(col)] /= 1000
        log("unit_error", col, s, e, factor=0.001)

    for _ in range(rng.integers(1, 3)):  # stuck values
        col = str(rng.choice(COLUMNS))
        s, e = place.take(int(rng.integers(12, 49)))
        value = float(df[col].iloc[s])
        df.iloc[s:e + 1, df.columns.get_loc(col)] = value
        log("stuck", col, s, e, value=value)

    for _ in range(rng.integers(0, 3)):  # negative generation
        s, e = place.take(int(rng.integers(1, 7)))
        c = df.columns.get_loc("wind_generation")
        df.iloc[s:e + 1, c] = -df.iloc[s:e + 1, c].abs()
        log("negative", "wind_generation", s, e)

    nan_blocks, row_blocks = [], []
    for _ in range(rng.integers(1, 4)):  # missing blocks
        s, e = place.take(int(rng.integers(1, 49)))
        if rng.random() < 0.5:
            col = str(rng.choice(COLUMNS))
            df.iloc[s:e + 1, df.columns.get_loc(col)] = np.nan
            log("missing_block", col, s, e, mode="nan")
            nan_blocks.append((s, e))
        else:
            log("missing_block", None, s, e, mode="rows_removed")
            row_blocks.append((s, e))

    # --- duplicates: pick timestamps away from everything else ---
    dup_positions = []
    for _ in range(rng.integers(2, 7)):
        s, _e = place.take(1)
        dup_positions.append(s)
    dup_positions.sort()
    truth.append({"type": "duplicate", "column": None,
                  "start": iso(idx[dup_positions[0]]), "end": iso(idx[dup_positions[-1]]),
                  "timestamps": [iso(idx[p]) for p in dup_positions], "hours": len(dup_positions)})

    # Remove rows last (positions above refer to the complete index).
    drop = np.zeros(len(df), dtype=bool)
    for s, e in row_blocks:
        drop[s:e + 1] = True
    duplicates = df.iloc[dup_positions]
    df = pd.concat([df[~drop], duplicates]).sort_index(kind="stable")

    truth.sort(key=lambda t: t["start"])
    return df, truth


HARD_DIR = OUT_DIR / "hard"
HARD_COLUMNS = ["wind_generation", "solar_generation", "load", "windspeed_100m", "temperature"]
RAW_TS = Path("data/raw/time_series_60min_singleindex.csv")


def load_hard_base() -> pd.DataFrame:
    """2019 with solar generation added from the raw OPSD file."""
    base = pd.read_parquet(MERGED_FILE).loc[YEAR, ["wind_generation", "load", "windspeed_100m", "temperature"]]
    solar = pd.read_csv(RAW_TS, usecols=["utc_timestamp", "DE_solar_generation_actual"])
    solar["utc_timestamp"] = pd.to_datetime(solar["utc_timestamp"], utc=True)
    solar = solar.set_index("utc_timestamp")["DE_solar_generation_actual"].loc[YEAR]
    base["solar_generation"] = solar.reindex(base.index)
    return base[HARD_COLUMNS]


def corrupt_hard(clean: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, list[dict]]:
    """Subtle problems only (see the module docstring). Same truth format as corrupt()."""
    rng = np.random.default_rng(seed)
    df = clean.copy()
    idx = df.index
    place = Placer(idx, rng)
    truth: list[dict] = []

    def log(kind, column, s, e, **extra):
        truth.append({"type": kind, "column": column, "start": iso(idx[s]), "end": iso(idx[e]),
                      "hours": e - s + 1, **extra})

    for _ in range(rng.integers(2, 4)):  # small spikes, on an hour at or above the median
        col = str(rng.choice(["wind_generation", "load"]))
        for _ in range(100):
            s, _e = place.take(1)
            if df[col].iloc[s] >= df[col].median():
                break
            place.used.pop()
        factor = float(np.round(rng.uniform(2.5, 4), 1))
        log("spike", col, s, s, factor=factor, original=float(df[col].iloc[s]))
        df.iloc[s, df.columns.get_loc(col)] *= factor

    for _ in range(rng.integers(1, 3)):  # short freezes, never on a zero value
        col = str(rng.choice(["wind_generation", "load", "windspeed_100m", "temperature"]))
        for _ in range(100):
            s, e = place.take(int(rng.integers(6, 11)))
            if df[col].iloc[s] != 0:
                break
            place.used.pop()
        value = float(df[col].iloc[s])
        df.iloc[s:e + 1, df.columns.get_loc(col)] = value
        log("stuck", col, s, e, value=value)

    if rng.random() < 0.8:  # decimal-point slip
        col = str(rng.choice(["wind_generation", "load"]))
        s, e = place.take(int(rng.integers(24, 73)))
        df.iloc[s:e + 1, df.columns.get_loc(col)] /= 10
        log("unit_error", col, s, e, factor=0.1)

    s, e = place.take(int(rng.integers(1, 25)))  # one missing block
    col = str(rng.choice(HARD_COLUMNS))
    df.iloc[s:e + 1, df.columns.get_loc(col)] = np.nan
    log("missing_block", col, s, e, mode="nan")

    dup_positions = sorted(place.take(1)[0] for _ in range(int(rng.integers(1, 4))))
    truth.append({"type": "duplicate", "column": None,
                  "start": iso(idx[dup_positions[0]]), "end": iso(idx[dup_positions[-1]]),
                  "timestamps": [iso(idx[p]) for p in dup_positions], "hours": len(dup_positions)})
    df = pd.concat([df, df.iloc[dup_positions]]).sort_index(kind="stable")

    truth.sort(key=lambda t: t["start"])
    return df, truth


def save_csv(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    out.index = out.index.strftime(TS_FMT)
    out.index.name = "utc_timestamp"
    out.to_csv(path)


def load_csv(path: Path) -> pd.DataFrame:
    """Read a CSV written by save_csv (or any CSV with a utc_timestamp column)."""
    df = pd.read_csv(path)
    df["utc_timestamp"] = pd.to_datetime(df["utc_timestamp"], utc=True)
    return df.set_index("utc_timestamp")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create corrupted copies for agent evaluation")
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--hard", action="store_true", help="make the hard set in data/synthetic/hard/")
    args = parser.parse_args()

    if args.hard:
        clean = load_hard_base()
        assert clean.notna().all().all(), "base year must be complete"
        HARD_DIR.mkdir(parents=True, exist_ok=True)
        save_csv(clean, HARD_DIR / "clean_base.csv")
        for i in range(1, args.n + 1):
            df, truth = corrupt_hard(clean, seed=5000 + i)
            save_csv(df, HARD_DIR / f"hard_{i:02d}.csv")
            (HARD_DIR / f"hard_{i:02d}_truth.json").write_text(json.dumps(truth, indent=2))
            counts = pd.Series([t["type"] for t in truth]).value_counts().to_dict()
            print(f"hard_{i:02d}.csv  rows={len(df):,}  {counts}")
        print(f"\nSaved the hard set to {HARD_DIR}/")
        return

    if not MERGED_FILE.exists():
        raise SystemExit(f"{MERGED_FILE} not found. Run:  python -m forecast.data_loader")
    clean = pd.read_parquet(MERGED_FILE).loc[YEAR, COLUMNS]
    assert clean.notna().all().all(), "base year must be complete"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_csv(clean, OUT_DIR / "clean_base.csv")
    for i in range(1, args.n + 1):
        df, truth = corrupt(clean, seed=1000 + i)
        save_csv(df, OUT_DIR / f"corrupt_{i:02d}.csv")
        (OUT_DIR / f"corrupt_{i:02d}_truth.json").write_text(json.dumps(truth, indent=2))
        counts = pd.Series([t["type"] for t in truth]).value_counts().to_dict()
        print(f"corrupt_{i:02d}.csv  rows={len(df):,}  {counts}")
    print(f"\nSaved clean_base.csv and {args.n} corrupted files with ground truth to {OUT_DIR}/")


if __name__ == "__main__":
    main()
