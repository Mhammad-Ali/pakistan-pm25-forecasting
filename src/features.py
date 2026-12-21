"""Turn the hourly table into one training row per city per hour.

Each row describes the situation at hour t and its target is PM2.5 at t + 24h.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import HORIZON_HOURS, WEATHER_COLS

PM25_LAGS = [0, 1, 2, 3, 6, 12, 24, 48, 168]  # hours back from t


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["city", "observed_at"]).reset_index(drop=True)
    g = df.groupby("city", group_keys=False)
    out = df[["city", "observed_at"]].copy()

    # Recent pollution: the strongest signal for tomorrow's air
    for lag in PM25_LAGS:
        out[f"pm25_lag_{lag}h"] = g["pm25"].shift(lag)
    out["pm25_mean_24h"] = g["pm25"].transform(lambda s: s.rolling(24).mean())
    out["pm25_max_24h"] = g["pm25"].transform(lambda s: s.rolling(24).max())
    out["pm25_change_24h"] = out["pm25_lag_0h"] - out["pm25_lag_24h"]

    # Weather now and over the last day
    for col in WEATHER_COLS:
        out[f"{col}_now"] = df[col]
    out["wind_mean_24h"] = g["wind_speed_kmh"].transform(lambda s: s.rolling(24).mean())
    out["rain_sum_24h"] = g["precipitation_mm"].transform(lambda s: s.rolling(24).sum())

    # Weather at the target hour. In real use this would come from a weather
    # forecast; here we use observed weather, so models using it show the
    # upper bound reachable with a perfect weather forecast.
    for col in WEATHER_COLS:
        out[f"{col}_at_target"] = g[col].shift(-HORIZON_HOURS)

    # Calendar of the target hour, encoded as cycles so 23:00 sits next to 00:00
    target_time = g["observed_at"].shift(-HORIZON_HOURS)
    out["target_time"] = target_time
    hour = target_time.dt.hour
    month = target_time.dt.month
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["month_sin"] = np.sin(2 * np.pi * month / 12)
    out["month_cos"] = np.cos(2 * np.pi * month / 12)
    out["is_weekend"] = (target_time.dt.dayofweek >= 5).astype(float)

    # City as one-hot columns
    out = pd.concat([out, pd.get_dummies(df["city"], prefix="city", dtype=float)], axis=1)

    out["target"] = g["pm25"].shift(-HORIZON_HOURS)
    return out.dropna().reset_index(drop=True)


def feature_sets(frame: pd.DataFrame) -> dict[str, list[str]]:
    """History-only features, and history plus weather at the target hour."""
    excluded = {"city", "observed_at", "target_time", "target"}
    at_target = [c for c in frame.columns if c.endswith("_at_target")]
    history = [c for c in frame.columns if c not in excluded and c not in at_target]
    return {"history": history, "history_plus_weather": history + at_target}
