"""The ONLY things the agent can do to data: a fixed set of plain Python functions.

Safety rule: the LLM never writes or runs code. It can (a) ask for one of the
detector functions below to be run on a named column, and (b) pick a cleaning
action from the fixed list in schemas.Action. `apply_cleaning` checks every
request (column exists, period is valid, gap is short enough to interpolate,
factor is sensible) and refuses anything else.

Detectors return `Finding` objects with exact timestamps; the LLM refers to
them by ID, so it cannot misquote a time range.

Thresholds were calibrated on the clean 2019 data (see the README):
- spikes: clean data scores at most 6.2 on the neighbour score, injected
  spikes score 88 or more, so the threshold is 15
- scale shifts: clean wind generation never drops below 0.04x its 3-week
  median, a MW->GW error gives ~0.001x, so the threshold is 0.02x
- stuck values: clean data never repeats the same value more than 2 hours
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from agent.schemas import CleaningStep, Finding, LogEntry

TS_FMT = "%Y-%m-%dT%H:%M:%SZ"
MAX_INTERPOLATE_HOURS = 6
SPIKE_THRESHOLD = 15.0
SCALE_RATIO = 0.02
MAX_FINDINGS_PER_CALL = 10


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _iso(ts: pd.Timestamp) -> str:
    return ts.strftime(TS_FMT)


def value_columns(df: pd.DataFrame) -> list[str]:
    """Numeric data columns (the flag_<col> columns added by cleaning are excluded)."""
    return [c for c in df.columns
            if not c.startswith("flag_") and pd.api.types.is_numeric_dtype(df[c])]


def _unique_sorted(df: pd.DataFrame) -> pd.DataFrame:
    return df[~df.index.duplicated(keep="first")].sort_index()


def _hourly(df: pd.DataFrame) -> pd.DataFrame:
    """One row per hour (missing rows become NaN) for value checks."""
    return _unique_sorted(df).asfreq("h")


def _runs(mask: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """Consecutive True stretches in a boolean series on an hourly index."""
    mask = mask.fillna(False).astype(bool)
    if not mask.any():
        return []
    group = (mask != mask.shift()).cumsum()
    out = []
    for _, block in mask[mask].groupby(group[mask]):
        out.append((block.index[0], block.index[-1], len(block)))
    return out


def _cap(findings: list[Finding], limit: int = MAX_FINDINGS_PER_CALL, key=None) -> list[Finding]:
    """Keep the result short enough for a small LLM: the `limit` largest findings
    (by length, or by `key` if given)."""
    if len(findings) <= limit:
        return findings
    keep = sorted(findings, key=key or (lambda f: -f.hours))[:limit]
    return sorted(keep, key=lambda f: f.start)


def _context(x_all: pd.DataFrame, column: str, start, end, ref: str) -> str:
    """What the OTHER columns did over the same hours, so a reviewer can tell a
    data error (only this column changed) from a real event (related columns
    changed too). ref='neighbours': vs the 3 hours either side; ref='3 weeks':
    vs the rolling 3-week median."""
    parts = []
    for other in value_columns(x_all):
        if other == column:
            continue
        y = x_all[other]
        valid = y.dropna()
        if len(valid) == 0 or (valid > 0).mean() < 0.99:
            continue  # ratios are meaningless for columns that are often zero or negative
        if ref == "neighbours":
            s, e = pd.Timestamp(start), pd.Timestamp(end)
            around = pd.concat([y.loc[s - pd.Timedelta(hours=3): s - pd.Timedelta(hours=1)],
                                y.loc[e + pd.Timedelta(hours=1): e + pd.Timedelta(hours=3)]])
            base, now = around.median(), y.loc[s:e].mean()
        else:
            med = y.rolling(505, center=True, min_periods=126).median()
            base, now = med.loc[start:end].mean(), y.loc[start:end].mean()
        if pd.notna(base) and pd.notna(now) and abs(base) > 1e-9:
            parts.append(f"{other} {now / base:.2f}x")
    return f"; same hours, other columns vs {ref}: " + (", ".join(parts) if parts else "n/a")


def _is_flagged(df: pd.DataFrame, column: str, start, end) -> bool:
    flag = f"flag_{column}"
    return flag in df.columns and bool(df.loc[start:end, flag].fillna(False).all())


# ---------------------------------------------------------------------------
# Inspection tools
# ---------------------------------------------------------------------------

def profile(df: pd.DataFrame) -> dict:
    """Shape, dtypes, date range, duplicates and summary statistics of the table."""
    idx = df.index
    expected = len(pd.date_range(idx.min(), idx.max(), freq="h"))
    cols = value_columns(df)
    stats = df[cols].describe().T[["mean", "std", "min", "50%", "max"]].round(2)
    return {
        "rows": int(len(df)),
        "columns": {c: str(df[c].dtype) for c in df.columns},
        "start": _iso(idx.min()),
        "end": _iso(idx.max()),
        "expected_hourly_rows": int(expected),
        "duplicate_timestamps": int(idx.duplicated().sum()),
        "missing_values": {c: int(df[c].isna().sum()) for c in cols},
        "summary": stats.rename(columns={"50%": "median"}).to_dict(orient="index"),
    }


def find_missing(df: pd.DataFrame) -> list[Finding]:
    """Missing data: gaps in the hourly time index, and runs of NaN in each column."""
    u = _unique_sorted(df)
    findings = []
    step = u.index.to_series().diff()
    for ts, delta in step[step > pd.Timedelta(hours=1)].items():
        start, end = ts - delta + pd.Timedelta(hours=1), ts - pd.Timedelta(hours=1)
        hours = int(delta / pd.Timedelta(hours=1)) - 1
        findings.append(Finding(
            id="", tool="find_missing", kind="index_gap", column=None,
            start=_iso(start), end=_iso(end), hours=hours,
            detail=f"{hours} hourly rows are absent from the time index",
            suggested_type="missing_block"))

    # NaN runs are measured on a one-row-per-hour grid, so an absent hour inside a run of
    # empty values makes it one longer gap (hours = end - start + 1), never two short ones.
    # Runs made only of absent hours are skipped: the index_gap finding above covers them.
    hourly = u.asfreq("h")
    for col in value_columns(u):
        for start, end, n in _runs(hourly[col].isna()):
            if not u.loc[start:end, col].isna().any():
                continue
            flagged = _is_flagged(u, col, start, end)
            findings.append(Finding(
                id="", tool="find_missing", kind="nan_run", column=col,
                start=_iso(start), end=_iso(end), hours=n,
                detail=f"{n} consecutive NaN values" + (" (already marked as a gap)" if flagged else ""),
                suggested_type="missing_block", flagged=flagged))
    return findings


def find_duplicates(df: pd.DataFrame) -> list[Finding]:
    """Timestamps that appear more than once."""
    dup = df.index[df.index.duplicated(keep=False)].unique().sort_values()
    if len(dup) == 0:
        return []
    identical = all(len(df.loc[[ts]].drop_duplicates()) == 1 for ts in dup)
    shown = ", ".join(_iso(t) for t in dup[:10])
    return [Finding(
        id="", tool="find_duplicates", kind="duplicate_timestamps", column=None,
        start=_iso(dup[0]), end=_iso(dup[-1]), hours=len(dup),
        detail=f"{len(dup)} timestamps appear twice ({'identical' if identical else 'conflicting'} copies): {shown}",
        suggested_type="duplicate")]


def find_outliers(df: pd.DataFrame, column: str, threshold: float = SPIKE_THRESHOLD,
                  context: bool = False, limit: int = MAX_FINDINGS_PER_CALL) -> list[Finding]:
    """Upward spikes: hours far above their neighbours.

    Score = (value - median of the 3 hours before and after) / typical hour-to-hour
    change (robust: 1.4826 x median absolute deviation of hourly differences).
    Downward problems are covered by find_scale_shifts and find_negative.
    context=True adds what the other columns did at the same hours.
    """
    hourly = _hourly(df)
    x = hourly[column]
    ref = x
    valid = x.dropna()
    if len(valid) and (valid > 0).mean() >= 0.99:
        # For normally-positive columns, ignore implausible neighbours (negative or
        # ~1000x too small): otherwise the normal hour right next to a unit error or
        # a negative block would look like a spike.
        ref = x.where(x > SCALE_RATIO * valid.median())
    neighbours = pd.concat([ref.shift(k) for k in (1, 2, 3, -1, -2, -3)], axis=1).median(axis=1)
    d = ref.diff()
    scale = 1.4826 * (d - d.median()).abs().median()
    if not scale or math.isnan(scale):
        return []
    score = (x - neighbours) / scale
    findings = []
    for start, end, n in _runs(score > threshold):
        peak = score.loc[start:end].idxmax()
        findings.append(Finding(
            id="", tool="find_outliers", kind="spike", column=column,
            start=_iso(start), end=_iso(end), hours=n,
            detail=(f"value {x[peak]:,.1f} vs neighbour median {neighbours[peak]:,.1f} "
                    f"({x[peak] / neighbours[peak]:.1f}x, score {score[peak]:.0f}, threshold {threshold:.0f})"
                    + (_context(hourly, column, start, end, "neighbours") if context else "")),
            suggested_type="spike"))
    # Keep the strongest spikes (highest score), not the longest runs.
    return _cap(findings, limit, key=lambda f: -float(f.detail.split("score ")[1].split(",")[0]))


def find_scale_shifts(df: pd.DataFrame, column: str, ratio: float = SCALE_RATIO,
                      window: int = 505, context: bool = False,
                      limit: int = MAX_FINDINGS_PER_CALL) -> list[Finding]:
    """Periods where values are ~100-1000x smaller (or larger) than the surrounding
    3 weeks: the signature of a unit error such as MW written as GW.
    Only meaningful for columns that are normally positive.
    A larger `ratio` (e.g. 0.2) also catches 10x errors, but then flags genuinely
    calm or stormy periods too; context=True helps tell them apart."""
    hourly = _hourly(df)
    x = hourly[column]
    valid = x.dropna()
    if len(valid) == 0 or (valid > 0).mean() < 0.99:
        return []  # not applicable: the column is often zero or negative
    med = x.rolling(window, center=True, min_periods=window // 4).median()
    r = x / med
    findings = []
    # r > 0: negative values are find_negative's job, not a unit error.
    for start, end, n in _runs(((r > 0) & (r < ratio)) | (r > 1 / ratio)):
        if n < 3:
            continue
        typical = float(r.loc[start:end].median())
        factor = 10 ** round(-math.log10(typical))
        findings.append(Finding(
            id="", tool="find_scale_shifts", kind="scale_shift", column=column,
            start=_iso(start), end=_iso(end), hours=n,
            detail=(f"values are {typical:.4f}x the 3-week median for {n} h; "
                    f"multiplying by {factor:g} would restore the usual level"
                    + (_context(hourly, column, start, end, "3 weeks") if context else "")),
            suggested_type="unit_error"))
    return _cap(findings, limit)


def find_stuck_values(df: pd.DataFrame, column: str, min_run: int = 12,
                      limit: int = MAX_FINDINGS_PER_CALL) -> list[Finding]:
    """Runs where the same value repeats for min_run hours or more (a frozen sensor or feed)."""
    x = _hourly(df)[column]
    same = (x == x.shift(1)) & x.notna()
    findings = []
    for start, end, n in _runs(same):
        start = start - pd.Timedelta(hours=1)  # the run includes the first copy
        n += 1
        if n >= min_run:
            findings.append(Finding(
                id="", tool="find_stuck_values", kind="stuck", column=column,
                start=_iso(start), end=_iso(end), hours=n,
                detail=f"value {x[start]:,.3f} repeated for {n} consecutive hours (min_run {min_run})",
                suggested_type="stuck"))
    return _cap(findings, limit)


def find_negative(df: pd.DataFrame, column: str) -> list[Finding]:
    """Negative values. Real problems only for quantities that cannot be negative
    (generation, load, wind speed). If a column is often negative (e.g. temperature),
    one summary finding is returned instead of every run."""
    x = _hourly(df)[column]
    neg = x < 0
    if not neg.any():
        return []
    share = float(neg.sum() / x.notna().sum())
    if share > 0.01:
        return [Finding(
            id="", tool="find_negative", kind="often_negative", column=column,
            start=_iso(x[neg].index.min()), end=_iso(x[neg].index.max()), hours=int(neg.sum()),
            detail=(f"{int(neg.sum())} negative hours ({share:.1%} of values), minimum {x.min():,.2f}; "
                    "a column this often negative is probably a quantity that can be negative"),
            suggested_type=None)]
    findings = [Finding(
        id="", tool="find_negative", kind="negative", column=column,
        start=_iso(s), end=_iso(e), hours=n,
        detail=f"{n} negative values, minimum {x.loc[s:e].min():,.1f}",
        suggested_type="negative") for s, e, n in _runs(neg)]
    return _cap(findings)


COLUMN_TOOLS = {
    "find_outliers": find_outliers,
    "find_scale_shifts": find_scale_shifts,
    "find_stuck_values": find_stuck_values,
    "find_negative": find_negative,
}


# Detector settings. "standard" is what the main evaluation uses (thresholds
# calibrated on clean 2019 data). "high" is for the hard evaluation: lower
# thresholds catch subtle problems (2-4x spikes, 6-hour freezes, 10x unit errors)
# but also flag normal behaviour, so each finding needs judgement. It also adds
# context from the other columns and keeps more findings per call.
SENSITIVITY = {
    "standard": {},
    "high": {
        "find_outliers": {"threshold": 6.0, "context": True, "limit": 25},
        "find_scale_shifts": {"ratio": 0.2, "context": True, "limit": 25},
        "find_stuck_values": {"min_run": 6, "limit": 25},
        "find_negative": {},
    },
}


def run_check(name: str, df: pd.DataFrame, column: str, sensitivity: str = "standard") -> list[Finding]:
    return COLUMN_TOOLS[name](df, column, **SENSITIVITY[sensitivity].get(name, {}))


def run_all_checks(df: pd.DataFrame, sensitivity: str = "standard") -> list[Finding]:
    """Every detector on every column (used to verify cleaning)."""
    out = find_missing(df) + find_duplicates(df)
    for col in value_columns(df):
        for name in COLUMN_TOOLS:
            out += run_check(name, df, col, sensitivity)
    return out


# Schemas the LLM sees when it chooses which checks to run (tool calling).
# LangChain turns each class into a tool definition; we execute it ourselves.
class find_outliers_tool(BaseModel):
    """Find upward spikes in one column (hours far above their neighbours)."""
    column: str = Field(description="Column name")


class find_scale_shifts_tool(BaseModel):
    """Find unit errors in one column: periods ~1000x too small or too large."""
    column: str = Field(description="Column name")


class find_stuck_values_tool(BaseModel):
    """Find a frozen value in one column (same value for 12+ hours)."""
    column: str = Field(description="Column name")


class find_negative_tool(BaseModel):
    """Find negative values in one column."""
    column: str = Field(description="Column name")


for _cls, _name in [(find_outliers_tool, "find_outliers"), (find_scale_shifts_tool, "find_scale_shifts"),
                    (find_stuck_values_tool, "find_stuck_values"), (find_negative_tool, "find_negative")]:
    _cls.__name__ = _name
LLM_TOOL_SCHEMAS = [find_outliers_tool, find_scale_shifts_tool, find_stuck_values_tool, find_negative_tool]


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def _set_flag(df: pd.DataFrame, column: str, mask: pd.Series) -> None:
    flag = f"flag_{column}"
    if flag not in df.columns:
        df[flag] = False
    df.loc[mask, flag] = True


def _period_mask(df: pd.DataFrame, step: CleaningStep) -> pd.Series:
    start, end = pd.Timestamp(step.start), pd.Timestamp(step.end)
    start = start.tz_localize("UTC") if start.tzinfo is None else start  # naive times mean UTC
    end = end.tz_localize("UTC") if end.tzinfo is None else end
    if end < start:
        raise ValueError("end is before start")
    return (df.index >= start) & (df.index <= end)


def _columns(df: pd.DataFrame, step: CleaningStep) -> list[str]:
    if step.column is None:
        return value_columns(df)
    if step.column not in value_columns(df):
        raise ValueError(f"unknown column '{step.column}'")
    return [step.column]


def apply_cleaning(df: pd.DataFrame, step: CleaningStep) -> tuple[pd.DataFrame, LogEntry]:
    """Apply ONE cleaning step from the fixed list. Never modifies the input frame.

    Returns (new_frame, log_entry). Invalid or unsafe requests are refused with
    status 'skipped' or 'failed' and the frame is returned unchanged.
    """
    def done(frame, status, message, cells=0):
        return frame, LogEntry(step=step, status=status, message=message, cells_changed=int(cells))

    out = df.copy()
    try:
        if step.action == "drop_duplicates":
            dup = out.index.duplicated(keep="first")
            return done(out[~dup], "applied", f"dropped {dup.sum()} duplicate rows (kept first copy)",
                        dup.sum() * len(out.columns))

        if out.index.duplicated().any():
            return done(df, "failed", "timestamps are duplicated: run drop_duplicates first")

        if step.action == "reindex_hourly" or (
                step.action in ("interpolate_gap", "mark_gap")
                and len(out) != len(pd.date_range(out.index.min(), out.index.max(), freq="h"))):
            before = len(out)
            out = out.sort_index().asfreq("h")
            added = len(out) - before
            if step.action == "reindex_hourly":
                return done(out, "applied", f"inserted {added} empty rows for missing hours", added)

        mask = _period_mask(out, step)
        cols = _columns(out, step)
        n_rows = int(mask.sum())
        if n_rows == 0:
            return done(df, "skipped", "no rows in the requested period")

        if step.action == "interpolate_gap":
            # A gap's length is the WHOLE run of empty hours it belongs to, not just the part
            # inside the requested period: otherwise an absent hour in the middle of a long gap
            # would be filled from values many hours away.
            changed, too_long = 0, []
            for col in cols:
                allowed = pd.Series(False, index=out.index)
                for s, e, n in _runs(out[col].isna()):
                    in_run = (out.index >= s) & (out.index <= e)
                    if not (in_run & mask).any():
                        continue
                    if n > MAX_INTERPOLATE_HOURS:
                        too_long.append(f"{n} h in {col}")
                    else:
                        allowed |= in_run
                filled = out[col].interpolate(method="time", limit_area="inside")
                fill_mask = out[col].isna() & mask & allowed & filled.notna()
                out.loc[fill_mask, col] = filled[fill_mask]
                changed += int(fill_mask.sum())
            if too_long and changed == 0:
                return done(df, "skipped",
                            f"gap of {', '.join(too_long)} is longer than {MAX_INTERPOLATE_HOURS} h: "
                            "values must not be invented; use mark_gap")
            note = (f"; left gaps of {', '.join(too_long)} empty (longer than {MAX_INTERPOLATE_HOURS} h)"
                    if too_long else "")
            return done(out, "applied", f"linearly interpolated {changed} values{note}", changed)

        if step.action == "mark_gap":
            marked = 0
            for col in cols:
                m = pd.Series(mask, index=out.index) & out[col].isna()
                _set_flag(out, col, m)
                marked += int(m.sum())
            return done(out, "applied", f"left {marked} values missing and set flag_* = True", marked)

        if step.action == "clip_negative":
            changed = 0
            for col in cols:
                m = mask & (out[col] < 0)
                out.loc[m, col] = 0.0
                changed += int(m.sum())
            return done(out, "applied", f"set {changed} negative values to 0", changed)

        if step.action == "replace_spikes":
            if n_rows > MAX_INTERPOLATE_HOURS:
                return done(df, "skipped", f"period of {n_rows} h is too long to treat as a spike")
            for col in cols:
                out.loc[mask, col] = np.nan
                filled = out[col].interpolate(method="time", limit_area="inside")
                out.loc[mask, col] = filled[mask]
            return done(out, "applied", f"replaced {n_rows * len(cols)} spike values by interpolation",
                        n_rows * len(cols))

        if step.action == "rescale_period":
            f = step.factor
            if f is None or not (1e-4 <= abs(f) <= 1e4) or f <= 0 or f == 1:
                return done(df, "failed", f"invalid factor {f}: must be positive, not 1, between 1e-4 and 1e4")
            for col in cols:
                out.loc[mask, col] = out.loc[mask, col] * f
            return done(out, "applied", f"multiplied {n_rows * len(cols)} values by {f:g}", n_rows * len(cols))

        if step.action == "null_period":
            for col in cols:
                out.loc[mask, col] = np.nan
                _set_flag(out, col, pd.Series(mask, index=out.index))
            return done(out, "applied", f"set {n_rows * len(cols)} untrustworthy values to NaN and flagged them",
                        n_rows * len(cols))

        return done(df, "failed", f"unknown action {step.action}")
    except (ValueError, KeyError, TypeError) as err:
        return done(df, "failed", f"invalid step: {err}")


# ---------------------------------------------------------------------------
# Charts and patterns (for the report)
# ---------------------------------------------------------------------------

def plot(df: pd.DataFrame, column: str, start: str, end: str, path: Path,
         before: pd.DataFrame | None = None, title: str | None = None) -> Path:
    """Save a line chart of one column between start and end (optionally before vs after)."""
    from forecast.style import INK_2, apply_style
    import matplotlib.pyplot as plt

    apply_style()
    fig, ax = plt.subplots(figsize=(9, 3.2))
    if before is not None:
        b = _unique_sorted(before).loc[start:end, column]
        ax.plot(b.index, b.values, color="#9c9c9c", linestyle="--", label="Before cleaning")
    a = _unique_sorted(df).loc[start:end, column]
    ax.plot(a.index, a.values, color="#257de0", label="After cleaning" if before is not None else column)
    ax.set_title(title or column)
    ax.set_ylabel(column, color=INK_2)
    if before is not None:
        ax.legend(loc="upper left", ncol=2)
    fig.autofmt_xdate()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def describe_patterns(df: pd.DataFrame) -> dict:
    """Facts the report may cite: monthly means, daily profile, correlations."""
    u = _unique_sorted(df)
    cols = value_columns(u)
    monthly = u[cols].groupby(u.index.month).mean().round(1)
    hourly = u[cols].groupby(u.index.hour).mean()
    corr = u[cols].corr().round(2)
    return {
        "monthly_mean": {c: monthly[c].to_dict() for c in cols},
        "hour_of_day_mean": {c: {"lowest_hour_utc": int(hourly[c].idxmin()), "lowest": round(float(hourly[c].min()), 1),
                                 "highest_hour_utc": int(hourly[c].idxmax()), "highest": round(float(hourly[c].max()), 1)}
                             for c in cols},
        "correlation": {f"{a} vs {b}": float(corr.loc[a, b]) for i, a in enumerate(cols) for b in cols[i + 1:]},
    }
