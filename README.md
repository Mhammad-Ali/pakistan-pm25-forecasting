# 24-Hour PM2.5 Forecasting for Pakistani Cities

Forecasts PM2.5 air pollution 24 hours ahead for 7 Pakistani cities, using data from my
[weather and air quality data warehouse](https://github.com/Mhammad-Ali/pakistan-air-quality-warehouse).
It compares simple baselines with machine learning models, tracks every run in MLflow, and shows
where the forecasts fail.

**Main finding:** with one year of data, a simple "same as today" forecast is hard to beat. The best
realistic model is only **3% more accurate**, and **every model badly under-forecasts the worst smog
hours**, the ones people most need warning about.

## Setup

- **Data:** 60,144 hourly training rows from the warehouse's `fact_hourly_observation` table,
  15 Dec 2025 to 15 Dec 2026. Rawalpindi is excluded because it shares Islamabad's air quality grid cell.
- **Task:** at each hour, predict PM2.5 exactly 24 hours later.
- **Split by time, never at random:** train up to August 2026, validate on September–October, then
  refit and **test on 1 November – 15 December 2026**, the peak smog season (1,080 hours per city).
- **Features (34):** PM2.5 now and 1–168 hours ago, 24-hour mean, maximum and change; weather now and
  over the last 24 hours; hour and month as cycles; weekend; city.
- **Metric:** mean absolute error (MAE) in µg/m³, compared with the "same as today" baseline.

## Results

![Forecast error by model](docs/forecast_error_by_model.png)

| Model | MAE (µg/m³) | vs baseline |
| --- | --- | --- |
| Baseline: same as today | 24.2 | — |
| Baseline: last-24h average | 33.4 | 38% worse |
| Linear model | 23.5 | **3% better** (best realistic) |
| Gradient boosting | 24.5 | 1% worse |
| Gradient boosting, log change | 23.8 | 2% better |
| Linear model, log change | 27.0 | 12% worse |
| Gradient boosting + weather forecast* | 22.5 | 7% better |
| Gradient boosting, log change + weather forecast* | 21.5 | **11% better** |

\*Uses the observed weather at the target hour, i.e. a perfect weather forecast. It shows how much a
real weather forecast could add, so it is an upper bound, not a realistic result.

### What the results show

1. **Today's PM2.5 and yesterday's at the same hour carry most of the signal.** Shuffling either one
   raises the error by 9–13 µg/m³; no weather feature comes close.
   ![Feature importance](docs/feature_importance.png)
2. **Models help most on clean and moderate days.** For hours at 35–75 µg/m³, gradient boosting on
   the log change cuts error from 21.8 to 17.6 µg/m³ (19% lower).
3. **Every model fails on severe smog.** Above 150 µg/m³, the baseline under-forecasts by 29 µg/m³ on
   average and the models by 52–87 µg/m³. They learn to expect pollution to fall back toward normal,
   which is usually right, except during multi-day smog episodes.
   ![Bias by pollution level](docs/forecast_bias_by_level.png)
4. **Predicting the change on a log scale is a trade-off.** It improves moderate days and, with weather,
   gives the best overall result, but it shrinks extreme spikes and made the linear model's smog
   forecasts far worse (87 µg/m³ under-forecast).
5. **Weather at the target hour gives the clearest gain:** 7–11% better than the baseline overall,
   and 16–18% better in Faisalabad and Islamabad. Real weather forecasts are the most promising next step.
6. **Lahore is the hardest city.** No realistic model beat the baseline there; only the version with a
   perfect weather forecast did (6% better).
   ![Error by city](docs/forecast_error_by_city.png)

![Lahore timeline](docs/forecast_timeline_lahore.png)

## Why the models struggle

- **One year of data means one smog season.** Winter episodes above 150 µg/m³ are rare in training.
- **24 hours is a long horizon** for pollution that can build up or clear within hours.
- **Missing drivers:** emissions, crop-burning fires and temperature inversions are not in the data.
- **Modelled target:** PM2.5 is from the CAMS atmospheric model, not ground sensors.

## Next steps

1. Replace observed weather with **archived weather forecasts**, so the weather gain becomes realistic.
2. Add more years of history so the models see several smog seasons.
3. Train a separate model or a weighted loss for **severe smog**, judged on how well it warns
   when PM2.5 will cross 150 µg/m³, not only on average error.

## Experiment tracking

Every baseline and model is a run in MLflow, with its parameters and validation and test metrics,
including the weaker models, so the comparison is complete.

![MLflow runs](docs/mlflow_runs.png)

The eight runs of the final comparison, with test MAE, validation bias and test RMSE. The
"same as today" persistence baseline scores a test MAE of 24.2, and only the gradient boosting
models given the actual weather (`*_plus_weather`) clearly beat it.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5050    # open http://127.0.0.1:5050
```

(Port 5050, because macOS uses port 5000 for AirPlay.)

## Run it

Needs the [warehouse](https://github.com/Mhammad-Ali/pakistan-air-quality-warehouse) running with data loaded.

```bash
cp .env.example .env    # same database details as the warehouse
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.run_all --refresh    # reads the warehouse, trains, evaluates, draws charts
```

## Project structure

```
src/config.py     Horizon, time-based splits, paths
src/data.py       Reads the warehouse fact table
src/features.py   Lag, rolling, weather and calendar features
src/train.py      Baselines, models and MLflow logging
src/evaluate.py   Error metrics by city and pollution level
src/report.py     Tables and charts in docs/
src/run_all.py    Runs the whole pipeline
```

## Data credits

Weather and air quality data from [Open-Meteo](https://open-meteo.com) (CC BY 4.0); air quality from
the Copernicus Atmosphere Monitoring Service (CAMS) via Open-Meteo.
