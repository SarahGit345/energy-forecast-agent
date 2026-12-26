"""Shared chart style so every chart in reports/ looks the same.

Colours follow the entity, never its rank: XGBoost is always blue, persistence
orange, seasonal naive aqua, XGBoost-without-weather yellow, and the actual series is near-black ink.
The palette was checked for colour-blind separation; because two colours are
light on white, every chart has a legend and the numbers are also in tables.
"""

import matplotlib

matplotlib.use("Agg")  # write files, never open windows
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

MODEL_COLORS = {
    "actual": INK,
    "xgboost": "#257de0",
    "persistence": "#f47230",
    "seasonal_naive": "#00b894",
    "xgboost_no_weather": "#f2a600",
}
MODEL_LABELS = {
    "actual": "Actual",
    "xgboost": "XGBoost",
    "persistence": "Persistence (48 h)",
    "seasonal_naive": "Seasonal naive (1 week)",
    "xgboost_no_weather": "XGBoost, no weather",
}


def apply_style() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 130,
        "savefig.bbox": "tight",
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "legend.frameon": False,
        "lines.linewidth": 1.6,
        "font.size": 10,
    })
