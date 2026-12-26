"""Probabilistic day-ahead forecast: a P10 / P50 / P90 range instead of one number.

Run:  python -m forecast.quantiles     (also runs at the end of python -m forecast.train)

Why: a trader needs to know how far off a forecast could be, not only its
middle value. P10 means "actual output should be below this only 10% of the
time", P90 "below this 90% of the time", so the P10-P90 band should contain the
actual value in 80% of hours. That share is called COVERAGE.

How:
1. XGBoost with the quantile (pinball) loss learns P10, P50 and P90 in one
   model, with the same features and settings as the point model. Trees are
   chosen by early stopping on 2019.
2. Raw quantile models are usually overconfident (the band is too narrow).
   Conformal calibration fixes that: measure on 2019 how far actual values
   fall outside the band, and widen the band by the amount that makes 2019
   coverage 80%. (Alternative: fit a distribution to the errors, which
   assumes a shape such as normal; conformal assumes nothing about shape.)
3. Refit on 2015-2019 and forecast 2020 with the same widening. 2020 is never
   used for any choice, so its coverage is an honest out-of-sample number.

Baseline: persistence plus the 10th / 50th / 90th percentiles of its 2019
errors. The model has to beat this, just as the point model beats persistence.

Scores (test period, Jan-Sep 2020):
- coverage   share of hours inside P10-P90 (target 80%)
- width      average P90 - P10 in MW (narrower is better, at the same coverage)
- pinball    the quantile loss averaged over P10/P50/P90 (lower is better);
             it rewards a band that is both sharp and honest
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from forecast import store
from forecast.baselines import persistence
from forecast.features import build_features
from forecast.style import INK, INK_2, MODEL_COLORS, MODEL_LABELS, apply_style
from forecast.train import FIXED_PARAMS, MERGED_FILE, PARAMS_FILE, _rows, time_split

QUANTILES = np.array([0.1, 0.5, 0.9])
TARGET_COVERAGE = 0.8
INTERVALS_FILE = Path("data/processed/intervals.parquet")
REPORTS = Path("reports")
VARIANTS = ["xgboost", "xgboost_no_weather"]
BASELINE = "persistence"


# ---------------------------------------------------------------------------
# Small, testable pieces
# ---------------------------------------------------------------------------

def pinball_loss(actual: np.ndarray, pred: np.ndarray, q: float) -> float:
    """Quantile loss: under-forecasts cost q per MW, over-forecasts cost (1 - q)."""
    diff = np.asarray(actual) - np.asarray(pred)
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def sort_quantiles(pred: np.ndarray) -> np.ndarray:
    """Make P10 <= P50 <= P90 in every row (separate quantiles can cross)."""
    return np.sort(pred, axis=1)


def conformal_offset(actual: np.ndarray, low: np.ndarray, high: np.ndarray,
                     coverage: float = TARGET_COVERAGE) -> float:
    """How much to widen [low, high] on each side to reach `coverage` on this data.

    Score per hour = how far the actual value lies outside the band (negative
    when inside). The offset is the score's `coverage` quantile, with the usual
    small-sample correction (n + 1) / n. A negative offset narrows the band.
    """
    scores = np.maximum(low - actual, actual - high)
    n = len(scores)
    level = min(1.0, coverage * (n + 1) / n)
    return float(np.quantile(scores, level, method="higher"))


def interval_metrics(actual: pd.Series, p10: pd.Series, p50: pd.Series, p90: pd.Series) -> dict:
    ok = actual.notna() & p10.notna() & p50.notna() & p90.notna()
    a, lo, mid, hi = (s[ok].to_numpy() for s in (actual, p10, p50, p90))
    return {
        "coverage_pct": 100 * float(np.mean((a >= lo) & (a <= hi))),
        "width_mw": float(np.mean(hi - lo)),
        "pinball_mw": float(np.mean([pinball_loss(a, p, q) for p, q in zip((lo, mid, hi), QUANTILES)])),
        "below_p10_pct": 100 * float(np.mean(a < lo)),
        "above_p90_pct": 100 * float(np.mean(a > hi)),
        "hours": int(ok.sum()),
    }


def _band(pred: np.ndarray, offset: float, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Columns p10/p50/p90 after sorting and widening; generation is never below 0."""
    pred = sort_quantiles(pred)
    return pd.DataFrame({
        "p10": np.clip(pred[:, 0] - offset, 0, None),
        "p50": np.clip(pred[:, 1], 0, None),
        "p90": np.clip(pred[:, 2] + offset, 0, None),
    }, index=index)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def _quantile_model(params: dict, n_estimators: int, **extra) -> xgb.XGBRegressor:
    fixed = {k: v for k, v in FIXED_PARAMS.items() if k not in ("objective", "eval_metric")}
    return xgb.XGBRegressor(**fixed, **params, objective="reg:quantileerror",
                            quantile_alpha=QUANTILES, eval_metric="quantile",
                            n_estimators=n_estimators, **extra)


def fit_variant(X: pd.DataFrame, y: pd.Series, split: dict, params: dict) -> tuple[pd.DataFrame, dict]:
    """Train, calibrate on 2019, refit on 2015-2019, predict 2019 and 2020."""
    X_tr, y_tr = _rows(X, y, split["train"])
    X_va, y_va = _rows(X, y, split["validation"])

    # 1. Number of trees: early stopping on the validation year.
    model = _quantile_model(params, 3000, early_stopping_rounds=100)
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    n_trees = model.best_iteration + 1

    # 2. Calibration on 2019, with a model that never saw 2019 as training data.
    raw_val = sort_quantiles(model.predict(X_va, iteration_range=(0, n_trees)))
    offset = conformal_offset(y_va.to_numpy(), raw_val[:, 0], raw_val[:, 2])
    val = _band(model.predict(X.loc[split["validation"]], iteration_range=(0, n_trees)),
                offset, split["validation"])
    raw_val_band = _band(raw_val, 0.0, X_va.index)

    # 3. Final model on 2015-2019, same trees and offset, predicts 2020.
    final = _quantile_model(params, n_trees)
    final.fit(*_rows(X, y, split["train"].append(split["validation"])), verbose=False)
    raw_test = final.predict(X.loc[split["test"]])
    test = _band(raw_test, offset, split["test"])
    raw_test_band = _band(raw_test, 0.0, split["test"])

    info = {"n_estimators": n_trees, "conformal_offset_mw": round(offset, 1),
            "raw_coverage_validation_pct": round(100 * float(np.mean(
                (y_va >= raw_val_band.p10) & (y_va <= raw_val_band.p90))), 1),
            "raw_coverage_test_pct": None}
    y_te = y.loc[split["test"]]
    ok = y_te.notna()
    info["raw_coverage_test_pct"] = round(100 * float(np.mean(
        (y_te[ok] >= raw_test_band.p10[ok]) & (y_te[ok] <= raw_test_band.p90[ok]))), 1)
    return pd.concat([val, test]), info


def persistence_band(y: pd.Series, split: dict) -> pd.DataFrame:
    """Persistence plus the 10/50/90th percentiles of its 2019 errors."""
    base = persistence(y)
    err = (y - base).loc[split["validation"]].dropna()
    q10, q50, q90 = np.quantile(err, QUANTILES)
    idx = split["validation"].append(split["test"])
    b = base.loc[idx]
    return pd.DataFrame({"p10": (b + q10).clip(lower=0), "p50": (b + q50).clip(lower=0),
                         "p90": (b + q90).clip(lower=0)}, index=idx)


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------

def plot_interval_weeks(test: pd.DataFrame, weeks: dict, path: Path) -> None:
    """Rows: calm and windy week. Columns: with and without weather."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharey="row")
    for r, (title, start) in enumerate(weeks.items()):
        w = test.loc[start: start + pd.Timedelta(hours=167)]
        top = w[["actual", "xgboost_p90", "xgboost_no_weather_p90"]].to_numpy().max() / 1000 * 1.1
        for c, v in enumerate(VARIANTS):
            ax = axes[r, c]
            color = MODEL_COLORS[v]
            ax.fill_between(w.index, w[f"{v}_p10"] / 1000, w[f"{v}_p90"] / 1000,
                            color=color, alpha=0.25, linewidth=0, label="P10-P90 range")
            ax.plot(w.index, w[f"{v}_p50"] / 1000, color=color, label="P50 (median)")
            ax.plot(w.index, w["actual"] / 1000, color=INK, linewidth=1.3, label="Actual")
            ax.set_title(f"{MODEL_LABELS[v]}, {title.lower()} from {start:%d %b %Y}")
            ax.set_ylim(0, top)
            if c == 0:
                ax.set_ylabel("Wind generation (GW)")
            ax.tick_params(axis="x", labelsize=8)
    axes[0, 0].legend(loc="upper left", ncol=3)
    axes[0, 1].legend(loc="upper left", ncol=3)
    fig.suptitle("Day-ahead forecast ranges, test period 2020", x=0.01, ha="left",
                 color=INK_2, fontsize=9, y=0.995)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------

def main(country: str = "DE") -> pd.DataFrame:
    merged_path = Path(str(MERGED_FILE).format(country=country))
    if not merged_path.exists() or not PARAMS_FILE.exists():
        raise SystemExit("Run first:  python -m forecast.data_loader  and  python -m forecast.train")
    df = pd.read_parquet(merged_path)
    X, y = build_features(df, country)
    split = time_split(df.index)
    saved = json.loads(PARAMS_FILE.read_text())

    bands, infos = {}, {}
    for v in VARIANTS:
        params = {k: saved[v][k] for k in ("max_depth", "learning_rate")}
        print(f"Quantile model {v}: max_depth={params['max_depth']} learning_rate={params['learning_rate']}")
        bands[v], infos[v] = fit_variant(X[saved[v]["features"]], y, split, params)
        print(f"  {infos[v]['n_estimators']} trees; raw P10-P90 coverage on 2019 "
              f"{infos[v]['raw_coverage_validation_pct']}% -> widened each side by "
              f"{infos[v]['conformal_offset_mw']:,.0f} MW")
    bands[BASELINE] = persistence_band(y, split)

    idx = split["validation"].append(split["test"])
    out = pd.DataFrame({"split": np.where(idx < split["test"].min(), "validation", "test"),
                        "actual": y.loc[idx]}, index=idx)
    for name, b in bands.items():
        for col in ("p10", "p50", "p90"):
            out[f"{name}_{col}"] = b[col].reindex(idx)
    out.index.name = "utc_timestamp"
    INTERVALS_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(INTERVALS_FILE)

    # Scores
    rows = []
    for split_name in ["validation", "test"]:
        part = out[out["split"] == split_name]
        for name in [*VARIANTS, BASELINE]:
            m = interval_metrics(part["actual"], part[f"{name}_p10"], part[f"{name}_p50"], part[f"{name}_p90"])
            rows.append({"model": name, "split": split_name, **m})
    table = pd.DataFrame(rows)
    test = out[out["split"] == "test"]

    conn = store.connect()
    store.save_intervals(conn, test, [*VARIANTS, BASELINE])
    store.save_interval_metrics(conn, table)
    conn.close()

    print("\n=== P10-P90 ranges (target coverage 80%) ===")
    print(table.round(1).to_string(index=False))
    for v in VARIANTS:
        print(f"{v}: test coverage without calibration would be {infos[v]['raw_coverage_test_pct']}%")

    apply_style()
    REPORTS.mkdir(exist_ok=True)
    from forecast.evaluate import pick_sample_weeks
    weeks = pick_sample_weeks(test)
    plot_interval_weeks(test, weeks, REPORTS / "forecast_intervals.png")

    md = ["| Model | Coverage of P10-P90 (target 80%) | Average range width (MW) | Pinball loss (MW) |",
          "|---|---:|---:|---:|"]
    for _, r in table[table["split"] == "test"].iterrows():
        md.append(f"| {MODEL_LABELS[r.model]} | {r.coverage_pct:.1f}% | {r.width_mw:,.0f} | {r.pinball_mw:,.0f} |")
    (REPORTS / "forecast_intervals.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (REPORTS / "forecast_intervals.json").write_text(json.dumps(
        {"calibration": infos, "metrics": table.round(2).to_dict(orient="records")}, indent=2))
    print(f"\nSaved {INTERVALS_FILE}, reports/forecast_intervals.png/.md/.json and SQLite tables")
    return table


if __name__ == "__main__":
    main()
