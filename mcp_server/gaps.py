"""Gap tools behind the MCP server: load a CSV safely, find gaps, fill the short ones.

This file has no MCP code in it, so it can be tested directly. The actual work reuses the
agent's whitelisted tools (agent/tools.py): find_missing to find gaps and apply_cleaning
to fill or mark them. So the MCP server and the agent clean data in exactly the same way.

Failure handling:
- Bad input (wrong path, not a CSV, no utc_timestamp column, duplicate times...) raises
  InputError with a message that says what to fix. Retrying would not help.
- A file that is briefly locked (on Windows, e.g. while Excel has it open) raises
  PermissionError; read_csv_with_retry tries again a few times before giving up.
- Output is written to a temporary file first and then renamed, so a crash can never
  leave a half-written CSV behind.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
from pydantic import BaseModel

from agent.schemas import CleaningStep
from agent.tools import MAX_INTERPOLATE_HOURS, TS_FMT, _iso, apply_cleaning, find_missing, value_columns

ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_MB = 20


class InputError(ValueError):
    """The request or the file is wrong. The message tells the caller what to fix."""


# ---------------------------------------------------------------------------
# Results (what the MCP tools return, as structured JSON)
# ---------------------------------------------------------------------------

class Span(BaseModel):
    start: str
    end: str
    hours: int


class Gap(BaseModel):
    column: str
    start: str
    end: str
    hours: int
    fillable: bool  # short enough (<= max_gap_hours) and not at the edge of the data


class GapReport(BaseModel):
    file: str
    rows: int
    start: str
    end: str
    expected_rows: int  # one per hour from start to end
    duplicate_timestamps: int
    missing_rows: list[Span]  # hours absent from the file (they count as empty in every column)
    column_gaps: list[Gap]  # runs of empty hours per column, on a one-row-per-hour grid
    max_gap_hours: int


class LeftMissing(BaseModel):
    column: str
    start: str
    end: str
    hours: int
    reason: str


class FillReport(BaseModel):
    file: str
    output_path: str
    rows_added: int  # empty rows inserted for hours absent from the file
    values_filled: int
    values_left_missing: int
    filled: list[Gap]
    left_missing: list[LeftMissing]
    max_gap_hours: int


# ---------------------------------------------------------------------------
# Paths and loading
# ---------------------------------------------------------------------------

def data_root() -> Path:
    """The only folder the server may read from and write to (MCP_DATA_DIR, default data/)."""
    return Path(os.environ.get("MCP_DATA_DIR", ROOT / "data")).resolve()


def output_dir() -> Path:
    return data_root() / "processed" / "mcp"


def resolve_input(csv_path: str) -> Path:
    """Turn the caller's path into a safe, existing CSV path inside the data folder."""
    if not csv_path or not csv_path.strip():
        raise InputError("csv_path is empty")
    p = Path(csv_path.strip())
    if not p.is_absolute():
        # relative paths may be given from the project root ("data/...") or from the data folder
        p = (ROOT / p) if (ROOT / p).exists() else (data_root() / p)
    p = p.resolve()
    if not p.is_relative_to(data_root()):
        raise InputError("access denied: only files inside the server's data folder can be read")
    if p.suffix.lower() != ".csv":
        raise InputError(f"not a CSV file: {p.name}")
    if not p.is_file():
        raise InputError(f"file not found: {csv_path}")
    size_mb = p.stat().st_size / 1e6
    if size_mb > MAX_FILE_MB:
        raise InputError(f"file is {size_mb:.1f} MB; the limit is {MAX_FILE_MB} MB")
    return p


def read_csv_with_retry(path: Path, attempts: int = 3, delay_s: float = 0.2,
                        reader=pd.read_csv) -> pd.DataFrame:
    """Read a CSV, retrying if the file is briefly locked by another program.

    Only PermissionError is retried: it is the error Windows gives for a file that another
    program holds open, which usually clears within a second. Any other error is raised at once.
    """
    for attempt in range(1, attempts + 1):
        try:
            return reader(path)
        except PermissionError:
            if attempt == attempts:
                raise InputError(f"{path.name} is locked by another program "
                                 f"(tried {attempts} times); close it and try again") from None
            time.sleep(delay_s * 2 ** (attempt - 1))  # 0.2 s, 0.4 s, ...


def load_series(csv_path: str) -> tuple[Path, pd.DataFrame]:
    """Load an hourly CSV with a utc_timestamp column, checking it on the way."""
    path = resolve_input(csv_path)
    try:
        df = read_csv_with_retry(path)
    except pd.errors.EmptyDataError:
        raise InputError(f"{path.name} is empty") from None
    except (pd.errors.ParserError, UnicodeDecodeError) as err:
        raise InputError(f"{path.name} is not a readable CSV: {err}") from None

    if "utc_timestamp" not in df.columns:
        found = ", ".join(map(str, df.columns[:10]))
        raise InputError(f"{path.name} has no utc_timestamp column (found: {found})")
    ts = pd.to_datetime(df["utc_timestamp"], utc=True, errors="coerce")
    if ts.isna().any():
        bad = df.loc[ts.isna(), "utc_timestamp"].astype(str).head(3).tolist()
        raise InputError(f"{int(ts.isna().sum())} timestamps could not be read, e.g. {bad}")
    df = df.drop(columns="utc_timestamp").set_index(ts.rename("utc_timestamp"))
    if len(df) < 2:
        raise InputError(f"{path.name} needs at least 2 rows, found {len(df)}")
    off_hour = (df.index != df.index.floor("h"))
    if off_hour.any():
        raise InputError(f"{int(off_hour.sum())} timestamps are not on the hour "
                         f"(e.g. {_iso(df.index[off_hour][0])}); this tool expects hourly data")
    if not value_columns(df):
        raise InputError(f"{path.name} has no numeric columns besides utc_timestamp")
    return path, df


def check_max_gap(max_gap_hours: int) -> int:
    if not 1 <= max_gap_hours <= MAX_INTERPOLATE_HOURS:
        raise InputError(f"max_gap_hours must be between 1 and {MAX_INTERPOLATE_HOURS}: "
                         "longer gaps are marked, never filled with invented values")
    return max_gap_hours


# ---------------------------------------------------------------------------
# The two tools
# ---------------------------------------------------------------------------

def _edge(start: pd.Timestamp, end: pd.Timestamp, index: pd.DatetimeIndex) -> bool:
    """A run that touches the first or last hour has no value on one side to interpolate from."""
    return start == index.min() or end == index.max()


def column_gaps(hourly: pd.DataFrame, max_gap_hours: int) -> list[Gap]:
    """Runs of empty hours in each column of a one-row-per-hour frame.

    Both tools use this, so a gap that detect_gaps calls fillable is exactly one that
    fill_short_gaps fills. Working on the hourly grid matters: an empty value next to an
    absent hour is one longer gap, not two short ones.
    """
    gaps = []
    for f in find_missing(hourly):  # on an hourly grid, find_missing only returns NaN runs
        start, end = pd.Timestamp(f.start), pd.Timestamp(f.end)
        fillable = f.hours <= max_gap_hours and not _edge(start, end, hourly.index)
        gaps.append(Gap(column=f.column, start=f.start, end=f.end, hours=f.hours, fillable=fillable))
    return gaps


def detect_gaps(csv_path: str, max_gap_hours: int = MAX_INTERPOLATE_HOURS) -> GapReport:
    """Find missing hours and runs of empty values, and say which ones are short enough to fill."""
    check_max_gap(max_gap_hours)
    path, df = load_series(csv_path)
    unique = df[~df.index.duplicated()].sort_index()
    missing_rows = [Span(start=f.start, end=f.end, hours=f.hours)
                    for f in find_missing(unique) if f.kind == "index_gap"]
    return GapReport(
        file=path.name, rows=len(df), start=_iso(unique.index.min()), end=_iso(unique.index.max()),
        expected_rows=len(pd.date_range(unique.index.min(), unique.index.max(), freq="h")),
        duplicate_timestamps=int(df.index.duplicated().sum()),
        missing_rows=missing_rows, column_gaps=column_gaps(unique.asfreq("h"), max_gap_hours),
        max_gap_hours=max_gap_hours)


def fill_short_gaps(csv_path: str, max_gap_hours: int = MAX_INTERPOLATE_HOURS) -> FillReport:
    """Fill gaps of up to max_gap_hours by linear interpolation; mark longer ones, never invent them.

    Writes the result to data/processed/mcp/<name>_filled.csv with a flag_<column> column
    that is True wherever a value was left missing on purpose.
    """
    check_max_gap(max_gap_hours)
    path, df = load_series(csv_path)
    if df.index.duplicated().any():
        raise InputError(f"{int(df.index.duplicated().sum())} duplicate timestamps: remove them first "
                         "(two rows for one hour would make the filled values ambiguous)")

    def run(step: CleaningStep, frame: pd.DataFrame) -> pd.DataFrame:
        new, log = apply_cleaning(frame, step)
        if log.status != "applied":  # should not happen; fail loudly rather than skip silently
            raise RuntimeError(f"{step.action} on {step.column} failed: {log.message}")
        return new

    out = run(CleaningStep(issue_id="G0", action="reindex_hourly"), df.sort_index())
    rows_added = len(out) - len(df)

    filled, left = [], []
    for g in column_gaps(out, max_gap_hours):
        step = dict(issue_id="G", column=g.column, start=g.start, end=g.end)
        if g.fillable:
            out = run(CleaningStep(action="interpolate_gap", **step), out)
            filled.append(g)
        else:
            out = run(CleaningStep(action="mark_gap", **step), out)
            reason = (f"longer than {max_gap_hours} h" if g.hours > max_gap_hours
                      else "at the edge of the data (no value on one side)")
            left.append(LeftMissing(column=g.column, start=g.start, end=g.end, hours=g.hours, reason=reason))

    target = output_dir() / f"{path.stem}_filled.csv"
    write_csv_atomic(out, target)
    return FillReport(
        file=path.name, output_path=target.relative_to(data_root().parent).as_posix()
        if target.is_relative_to(data_root().parent) else str(target),
        rows_added=rows_added, values_filled=sum(g.hours for g in filled),
        values_left_missing=sum(g.hours for g in left), filled=filled, left_missing=left,
        max_gap_hours=max_gap_hours)


def write_csv_atomic(df: pd.DataFrame, target: Path) -> None:
    """Write to a temporary file, then rename: readers see the old file or the new one, never half."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".csv.tmp")
    out = df.copy()
    out.index = out.index.strftime(TS_FMT)
    out.to_csv(tmp, index_label="utc_timestamp")
    os.replace(tmp, target)
