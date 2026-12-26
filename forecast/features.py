"""Build model features for day-ahead wind forecasting, using only information
available when the forecast is made.

The forecast setup (why the smallest lag is 48 hours)
-----------------------------------------------------
A day-ahead bid is made around noon on day D for every hour of day D+1.
Depending on the hour, the target is 12 to 35 hours after the bid, and the
latest generation figures are usually published with a delay. To stay safe we
follow the spec: we treat every target hour as 24-47 hours ahead, so the most
recent generation value we may ever use is 48 hours before the target hour.

Every generation feature is therefore built from `y.shift(48)` or older. In
pandas, `shift(k)` moves values k rows later, so the row for hour t holds the
value from hour t-k. Because data_loader guarantees exactly one row per hour,
"k rows" means "k hours".

Weather: we use ERA5 reanalysis, i.e. the weather that actually happened. In
real life you would only have a weather forecast, which has errors, so our
results are optimistic. This is stated in the README.
"""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

TARGET = "wind_generation"
MIN_LAG = 48  # hours: nothing more recent than this is ever used
LAGS = (48, 72, 168)
ROLL_WINDOWS = (24, 168)


def lag_features(y: pd.Series) -> pd.DataFrame:
    """Past generation: plain lags and rolling stats, all ending at t-48 or earlier."""
    out = pd.DataFrame(index=y.index)
    for lag in LAGS:
        out[f"lag_{lag}"] = y.shift(lag)

    # Shift FIRST, then roll: the window for hour t covers t-48-w+1 .. t-48.
    # (Rolling first and shifting after would give the same answer here, but
    # shifting first makes the "no peeking" rule obvious when reading the code.)
    past = y.shift(MIN_LAG)
    for w in ROLL_WINDOWS:
        roll = past.rolling(window=w, min_periods=w // 2)
        out[f"roll_mean_{w}"] = roll.mean()
        out[f"roll_std_{w}"] = roll.std()
    return out


def calendar_features(index: pd.DatetimeIndex, country: str = "DE") -> pd.DataFrame:
    """Hour, weekday, month and public holiday flag. Always known in advance."""
    local = index.tz_convert("Europe/Berlin") if country == "DE" else index
    years = range(index.year.min(), index.year.max() + 1)
    country_holidays = holidays.country_holidays(country, years=years)
    return pd.DataFrame(
        {
            "hour": local.hour,
            "day_of_week": local.day_of_week,
            "month": local.month,
            "is_holiday": [d in country_holidays for d in local.date],
        },
        index=index,
    ).astype({"is_holiday": int})


def weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """Weather for the target hour itself (a stand-in for a weather forecast).

    Power in the wind is 0.5 * air density * area * v^3, so we add v^3.
    Real turbines follow this only up to their rated speed, then output is
    flat, so the model also gets plain v and can learn the S-shaped curve.
    """
    out = pd.DataFrame(index=df.index)
    out["windspeed_100m"] = df["windspeed_100m"]
    out["windspeed_100m_cubed"] = df["windspeed_100m"] ** 3
    out["windspeed_10m"] = df["windspeed_10m"]
    out["temperature"] = df["temperature"]
    return out


def capacity_feature(df: pd.DataFrame) -> pd.Series:
    """Installed wind capacity (MW), forward-filled.

    Capacity is public and changes slowly, so it is known at forecast time.
    forward-fill only copies PAST values forward, so it cannot leak the future.
    In this data, capacity is missing for 2020, so 2020 uses the last 2019 value.
    """
    return df["wind_capacity"].ffill().rename("wind_capacity")


def build_features(df: pd.DataFrame, country: str = "DE") -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y): one row per target hour, features only from allowed info."""
    y = df[TARGET].rename(TARGET)
    X = pd.concat(
        [
            lag_features(y),
            calendar_features(df.index, country),
            weather_features(df),
            capacity_feature(df),
        ],
        axis=1,
    )
    return X.astype(np.float32), y
