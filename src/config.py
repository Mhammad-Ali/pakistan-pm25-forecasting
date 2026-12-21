"""Shared settings: forecast horizon, time-based data splits and paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DOCS_DIR = ROOT / "docs"
MLFLOW_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
EXPERIMENT = "pm25-24h-forecast"

HORIZON_HOURS = 24  # predict PM2.5 exactly 24 hours ahead

# Split by the time being forecast, never at random, so the model is always
# tested on a period it has not seen. The test period covers the autumn-winter
# smog season, the hardest part of the year to forecast.
TRAIN_END = "2026-09-01"   # train: before this
VALID_END = "2026-11-01"   # validation: Sep-Oct; test: from Nov onwards

WEATHER_COLS = ["temperature_c", "humidity_pct", "precipitation_mm", "wind_speed_kmh"]
