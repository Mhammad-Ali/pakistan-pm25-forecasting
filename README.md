# 24-Hour PM2.5 Forecasting for Pakistani Cities

Forecasts PM2.5 air pollution 24 hours ahead for 7 Pakistani cities, using data from my
[weather and air quality data warehouse](https://github.com/Mhammad-Ali/pakistan-air-quality-warehouse).
Compares simple baselines with machine learning models and shows where the forecasts fail.

> Work in progress: results are added after the full run.

## Run it

```bash
cp .env.example .env    # same database details as the warehouse project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.run_all --refresh
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse experiments at http://127.0.0.1:5000
```
# pakistan-pm25-forecasting
