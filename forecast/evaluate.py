"""Score the model and baselines, draw charts, and store everything in SQLite.

Run:  python -m forecast.evaluate     (uses predictions saved by forecast.train)

Metrics (all in MW unless stated):
- MAE   mean absolute error: the average size of a miss. Easy to explain.
- RMSE  root mean squared error: like MAE but punishes big misses more. For a
        trader, big misses are the expensive ones (imbalance costs).
- nMAE  MAE as a % of something, so countries and years can be compared.
        Main number: MAE / mean installed wind capacity in the period.
        Also shown: MAE / mean actual generation (larger, because generation
        is on average only ~20-25% of capacity).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from forecast import store
from forecast.style import INK_2, MODEL_COLORS, MODEL_LABELS, apply_style
from forecast.train import MODEL_FILE, PREDICTIONS_FILE

REPORTS = Path("reports")
MODELS = ["xgboost", "persistence", "seasonal_naive", "xgboost_no_weather"]


def compute_metrics(actual: pd.Series, pred: pd.Series, capacity: pd.Series) -> dict:
    ok = actual.notna() & pred.notna()
    a, p, c = actual[ok], pred[ok], capacity[ok]
    err = p - a
    mae = float(np.mean(np.abs(err)))
    return {
        "mae_mw": mae,
        "rmse_mw": float(np.sqrt(np.mean(err ** 2))),
        "nmae_capacity_pct": 100 * mae / float(c.mean()),
        "nmae_mean_pct": 100 * mae / float(a.mean()),
        "hours": int(ok.sum()),
    }


def metrics_table(pred: pd.DataFrame) -> pd.DataFrame:
    rows = {m: compute_metrics(pred["actual"], pred[m], pred["wind_capacity"]) for m in MODELS}
    table = pd.DataFrame(rows).T
    base = table.loc["persistence", "mae_mw"]
    table["mae_vs_persistence_pct"] = 100 * (table["mae_mw"] - base) / base
    return table


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def plot_error_by_hour_and_month(test: pd.DataFrame, path: Path) -> None:
    abs_err = pd.DataFrame({m: (test[m] - test["actual"]).abs() for m in MODELS})
    by_hour = abs_err.groupby(test.index.hour).mean()
    by_month = abs_err.groupby(test.index.month).mean()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, data, xlabel in [(axes[0], by_hour, "Hour of day (UTC)"),
                             (axes[1], by_month, "Month (2020)")]:
        for m in MODELS:
            ax.plot(data.index, data[m], color=MODEL_COLORS[m], label=MODEL_LABELS[m],
                    marker="o", markersize=4)
        ax.set_xlabel(xlabel)
        ax.set_ylim(0, abs_err.groupby(test.index.month).mean().to_numpy().max() * 1.08)
    axes[0].set_ylabel("Mean absolute error (MW)")
    axes[0].set_title("Error by hour of day")
    axes[1].set_title("Error by month")
    axes[1].set_xticks(by_month.index)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.18), ncol=4)
    fig.suptitle("Test period, Jan-Sep 2020", x=0.01, ha="left", color=INK_2, fontsize=9, y=0.995)
    fig.savefig(path)
    plt.close(fig)


def pick_sample_weeks(test: pd.DataFrame) -> dict[str, pd.Timestamp]:
    """The calmest and windiest full Monday-to-Sunday weeks in the test period."""
    weekly = test["actual"].resample("W-MON", label="left", closed="left").agg(["mean", "count"])
    weekly = weekly[weekly["count"] == 168]
    return {"Calm week": weekly["mean"].idxmin(), "Windy week": weekly["mean"].idxmax()}


def plot_sample_weeks(test: pd.DataFrame, path: Path) -> dict[str, pd.Timestamp]:
    weeks = pick_sample_weeks(test)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    for ax, (title, start) in zip(axes, weeks.items()):
        w = test.loc[start: start + pd.Timedelta(hours=167)]
        for m, style in [("actual", "-"), ("xgboost", "-"), ("xgboost_no_weather", "-"),
                         ("persistence", "--")]:
            ax.plot(w.index, w[m] / 1000, style, color=MODEL_COLORS[m], label=MODEL_LABELS[m])
        ax.set_title(f"{title}: {start:%d %b %Y}")
        ax.set_ylabel("Wind generation (GW)")
        ax.set_ylim(0, w[["actual", "xgboost", "xgboost_no_weather", "persistence"]].to_numpy().max() / 1000 * 1.15)
    axes[0].legend(loc="upper left", ncol=4)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return weeks


def plot_feature_importance(model_file: Path, path: Path) -> pd.Series:
    booster = xgb.Booster()
    booster.load_model(model_file)
    gain = pd.Series(booster.get_score(importance_type="total_gain"))
    share = (gain / gain.sum() * 100).sort_values()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(share.index, share.values, color=MODEL_COLORS["xgboost"], height=0.6)
    for y, v in enumerate(share.values):
        if v >= 2:
            ax.text(v + 0.5, y, f"{v:.0f}%", va="center", color=INK_2, fontsize=9)
    ax.set_xlabel("Share of total gain (%)")
    ax.set_title("XGBoost feature importance")
    ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)
    return share.sort_values(ascending=False)


def plot_power_curve(pred: pd.DataFrame, path: Path) -> None:
    """Capacity factor vs wind speed: shows why speed^3 holds only at low speeds."""
    cf = pred["actual"] / pred["wind_capacity"]
    fig, ax = plt.subplots(figsize=(7, 5))
    hb = ax.hexbin(pred["windspeed_100m"], cf, gridsize=45, cmap="Blues", mincnt=1, linewidths=0)
    fig.colorbar(hb, ax=ax, label="Hours")
    ax.set_xlabel("Country-average wind speed at 100 m (m/s)")
    ax.set_ylabel("Capacity factor (generation / installed capacity)")
    ax.set_title("Wind power curve, Germany 2019-2020")
    ax.set_ylim(0, 1)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------

def main() -> None:
    if not PREDICTIONS_FILE.exists():
        raise SystemExit(f"{PREDICTIONS_FILE} not found. Run:  python -m forecast.train")
    pred = pd.read_parquet(PREDICTIONS_FILE)
    REPORTS.mkdir(exist_ok=True)
    apply_style()

    conn = store.connect()
    tables = {}
    for split in ["validation", "test"]:
        part = pred[pred["split"] == split]
        tables[split] = metrics_table(part)
        store.save_metrics(conn, tables[split], split)
    test = pred[pred["split"] == "test"]
    n = store.save_forecasts(conn, test["actual"], {m: test[m] for m in MODELS})

    pd.set_option("display.width", 140)
    for split, table in tables.items():
        cap = pred.loc[pred["split"] == split, "wind_capacity"].mean()
        print(f"=== {split} metrics (mean installed capacity {cap:,.0f} MW) ===")
        print(table.round(1).to_string(), "\n")

    print("Average error by month, from SQLite (store.ERROR_BY_MONTH_SQL):")
    by_month = store.query(conn, store.ERROR_BY_MONTH_SQL)
    print(by_month.pivot(index="month", columns="model", values="mae_mw").to_string(), "\n")
    conn.close()

    plot_error_by_hour_and_month(test, REPORTS / "forecast_error_by_hour_month.png")
    weeks = plot_sample_weeks(test, REPORTS / "forecast_sample_weeks.png")
    importance = plot_feature_importance(MODEL_FILE, REPORTS / "forecast_feature_importance.png")
    plot_power_curve(pred, REPORTS / "forecast_power_curve.png")

    print("Top features by gain (%):")
    print(importance.head(8).round(1).to_string())
    print(f"\nSample weeks: {', '.join(f'{k} {v:%Y-%m-%d}' for k, v in weeks.items())}")

    # A markdown copy of the results for the README.
    md = ["| Model | MAE (MW) | RMSE (MW) | nMAE, % of capacity | nMAE, % of mean gen. | MAE vs persistence |",
          "|---|---:|---:|---:|---:|---:|"]
    for m, r in tables["test"].iterrows():
        md.append(f"| {MODEL_LABELS[m]} | {r.mae_mw:,.0f} | {r.rmse_mw:,.0f} | "
                  f"{r.nmae_capacity_pct:.1f}% | {r.nmae_mean_pct:.1f}% | {r.mae_vs_persistence_pct:+.0f}% |")
    (REPORTS / "forecast_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nWrote {n:,} forecast rows to {store.DB_PATH}; charts and forecast_results.md in {REPORTS}/")


if __name__ == "__main__":
    main()
