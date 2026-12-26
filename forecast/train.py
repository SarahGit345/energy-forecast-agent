"""Train the day-ahead wind model and evaluate it against the baselines.

Run:  python -m forecast.train      (trains, then runs forecast.evaluate)

Steps:
1. Load the merged data (data/processed/merged_DE.parquet, from data_loader).
2. Build features (forecast/features.py) and split BY TIME:
       train       2015-01-01 .. 2018-12-31
       validation  2019
       test        2020-01-01 .. 2020-09-30   (never looked at while tuning)
3. Light tuning: try a small grid of XGBoost settings, each with early
   stopping on the validation year; keep the one with the lowest validation MAE.
4. Refit the chosen settings on train + validation (2015-2019), because the
   newest data is the most relevant (capacity keeps growing), then predict 2020.
5. Do all of this twice: with weather features, and without them.
6. Save the models and the predictions, then run the evaluation and the
   probabilistic (P10/P50/P90) forecast in forecast/quantiles.py.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from forecast.baselines import persistence, seasonal_naive
from forecast.features import build_features

MERGED_FILE = Path("data/processed/merged_{country}.parquet")
MODEL_DIR = Path("models")
MODEL_FILE = MODEL_DIR / "xgb_wind.json"
PARAMS_FILE = MODEL_DIR / "xgb_wind_params.json"
PREDICTIONS_FILE = Path("data/processed/predictions.parquet")
WEATHER_COLS = ["windspeed_100m", "windspeed_100m_cubed", "windspeed_10m", "temperature"]

TRAIN_END = "2018-12-31 23:00"
VAL_START, VAL_END = "2019-01-01 00:00", "2019-12-31 23:00"
TEST_START = "2020-01-01 00:00"

PARAM_GRID = {
    "max_depth": [4, 6, 8],
    "learning_rate": [0.03, 0.1],
}
FIXED_PARAMS = {
    "objective": "reg:squarederror",
    "eval_metric": "mae",
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": -1,
}


def time_split(index: pd.DatetimeIndex) -> dict[str, pd.DatetimeIndex]:
    """Return the train / validation / test timestamps. Never shuffled."""
    return {
        "train": index[index <= pd.Timestamp(TRAIN_END, tz="UTC")],
        "validation": index[(index >= pd.Timestamp(VAL_START, tz="UTC"))
                            & (index <= pd.Timestamp(VAL_END, tz="UTC"))],
        "test": index[index >= pd.Timestamp(TEST_START, tz="UTC")],
    }


def _rows(X: pd.DataFrame, y: pd.Series, idx: pd.DatetimeIndex):
    """Select rows and drop hours where the target itself is missing."""
    keep = idx[y.loc[idx].notna().to_numpy()]
    return X.loc[keep], y.loc[keep]


def tune(X: pd.DataFrame, y: pd.Series, split: dict) -> tuple[dict, int, pd.DataFrame]:
    """Small grid search, scored on the validation year only."""
    X_tr, y_tr = _rows(X, y, split["train"])
    X_va, y_va = _rows(X, y, split["validation"])

    results = []
    for depth, lr in itertools.product(PARAM_GRID["max_depth"], PARAM_GRID["learning_rate"]):
        model = xgb.XGBRegressor(
            **FIXED_PARAMS, max_depth=depth, learning_rate=lr,
            n_estimators=3000, early_stopping_rounds=100,
        )
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        mae = float(np.mean(np.abs(model.predict(X_va) - y_va)))
        results.append({"max_depth": depth, "learning_rate": lr,
                        "best_n_estimators": model.best_iteration + 1, "val_mae_mw": round(mae, 1)})
        print(f"  max_depth={depth} learning_rate={lr:<5} trees={model.best_iteration + 1:<5} "
              f"validation MAE={mae:,.0f} MW")

    table = pd.DataFrame(results).sort_values("val_mae_mw")
    best = table.iloc[0]
    params = {"max_depth": int(best.max_depth), "learning_rate": float(best.learning_rate)}
    return params, int(best.best_n_estimators), table


def main(country: str = "DE") -> None:
    merged_path = Path(str(MERGED_FILE).format(country=country))
    if not merged_path.exists():
        raise SystemExit(f"{merged_path} not found. Run:  python -m forecast.data_loader")
    df = pd.read_parquet(merged_path)

    X, y = build_features(df, country)
    split = time_split(df.index)
    for name, idx in split.items():
        print(f"{name:<11} {idx.min()} -> {idx.max()}  ({len(idx):,} hours)")

    # Two variants of the model:
    #   xgboost             all features, incl. actual weather (optimistic upper bound)
    #   xgboost_no_weather  past generation + calendar + capacity only (pessimistic:
    #                       a real setup would have weather FORECASTS, which help a lot)
    variants = {
        "xgboost": list(X.columns),
        "xgboost_no_weather": [c for c in X.columns if c not in WEATHER_COLS],
    }
    fit_idx = split["train"].append(split["validation"])
    preds_by_variant, saved = {}, {}
    for name, cols in variants.items():
        print(f"\nTuning {name} on the validation year (2019):")
        params, n_trees, table = tune(X[cols], y, split)
        print(f"Best: {params}, {n_trees} trees")

        # Final model: refit on train + validation, then predict the test period.
        final = xgb.XGBRegressor(**FIXED_PARAMS, **params, n_estimators=n_trees)
        final.fit(*_rows(X[cols], y, fit_idx), verbose=False)
        # Validation-year predictions come from a model trained on train only,
        # so the 2019 numbers are honest out-of-sample numbers.
        val_model = xgb.XGBRegressor(**FIXED_PARAMS, **params, n_estimators=n_trees)
        val_model.fit(*_rows(X[cols], y, split["train"]), verbose=False)

        preds_by_variant[name] = pd.concat([
            pd.Series(val_model.predict(X.loc[split["validation"], cols]), index=split["validation"]),
            pd.Series(final.predict(X.loc[split["test"], cols]), index=split["test"]),
        ])
        saved[name] = (final, {**params, "n_estimators": n_trees, "features": cols,
                               "tuning": table.to_dict(orient="records")})

    preds = []
    for name in ["validation", "test"]:
        idx = split[name]
        preds.append(pd.DataFrame({
            "split": name,
            "actual": y.loc[idx],
            **{v: p.loc[idx] for v, p in preds_by_variant.items()},
            "persistence": persistence(y).loc[idx],
            "seasonal_naive": seasonal_naive(y).loc[idx],
            "wind_capacity": X.loc[idx, "wind_capacity"],
            "windspeed_100m": df.loc[idx, "windspeed_100m"],
        }, index=idx))
    predictions = pd.concat(preds)
    predictions.index.name = "utc_timestamp"

    MODEL_DIR.mkdir(exist_ok=True)
    saved["xgboost"][0].save_model(MODEL_FILE)
    saved["xgboost_no_weather"][0].save_model(MODEL_DIR / "xgb_wind_no_weather.json")
    PARAMS_FILE.write_text(json.dumps({k: v[1] for k, v in saved.items()}, indent=2))
    PREDICTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(PREDICTIONS_FILE)
    print(f"Saved model to {MODEL_FILE} and predictions to {PREDICTIONS_FILE}\n")

    from forecast import evaluate, quantiles
    evaluate.main()
    print("\nProbabilistic forecast (P10 / P50 / P90):")
    quantiles.main(country)


if __name__ == "__main__":
    main()
