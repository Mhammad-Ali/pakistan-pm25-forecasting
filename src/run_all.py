"""Run the full pipeline: load, build features, train, evaluate, report.

    python -m src.run_all            # uses the cached copy of the data if present
    python -m src.run_all --refresh  # re-reads the warehouse
"""
import argparse

from src.data import load_hourly
from src.features import build_features, feature_sets
from src.report import write_report
from src.train import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="re-read the warehouse")
    args = parser.parse_args()

    hourly = load_hourly(refresh=args.refresh)
    print(f"Loaded {len(hourly):,} hourly rows for {hourly['city'].nunique()} cities")
    frame = build_features(hourly)
    sets = feature_sets(frame)
    print(f"Built {len(frame):,} training rows, {len(sets['history_plus_weather'])} features")
    test, fitted = run_experiment(frame, sets)
    write_report(test, fitted)
    print("\nCharts and tables saved to docs/. Browse runs with: mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    main()
