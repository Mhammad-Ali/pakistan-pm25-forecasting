"""Error metrics, overall, by city and by pollution level."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Bands follow common PM2.5 alert levels (µg/m³)
BANDS = [0, 35, 75, 150, np.inf]
BAND_LABELS = ["0-35", "35-75", "75-150", "150+"]


def metrics(y_true, y_pred) -> dict[str, float]:
    err = np.asarray(y_pred) - np.asarray(y_true)
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((np.asarray(y_true) - np.mean(y_true)) ** 2))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),
        "r2": 1 - ss_res / ss_tot if ss_tot else float("nan"),
    }


def by_group(test: pd.DataFrame, pred_cols: list[str], group: str) -> pd.DataFrame:
    rows = []
    for key, part in test.groupby(group, observed=True):
        for col in pred_cols:
            m = metrics(part["target"], part[col])
            rows.append({group: key, "model": col, "hours": len(part), **m})
    return pd.DataFrame(rows)


def add_band(test: pd.DataFrame) -> pd.DataFrame:
    test = test.copy()
    test["pollution_band"] = pd.cut(test["target"], BANDS, labels=BAND_LABELS, right=False)
    return test
