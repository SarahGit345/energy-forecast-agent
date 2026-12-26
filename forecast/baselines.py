"""Simple baseline forecasts. A model is only worth using if it beats these.

Both use the same information limit as the model (nothing newer than 48 h).
"""

import pandas as pd


def persistence(y: pd.Series, lag_hours: int = 48) -> pd.Series:
    """'Tomorrow looks like the latest day we know': value at the same hour 48 h earlier."""
    return y.shift(lag_hours).rename("persistence")


def seasonal_naive(y: pd.Series, season_hours: int = 168) -> pd.Series:
    """Value at the same hour one week earlier (captures weekly patterns, which
    matter more for demand than for wind)."""
    return y.shift(season_hours).rename("seasonal_naive")
