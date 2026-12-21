"""Train baselines and models, evaluate on the test period, log everything to MLflow."""
from __future__ import annotations

import mlflow
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import EXPERIMENT, MLFLOW_URI, TRAIN_END, VALID_END
from src.evaluate import metrics


class LogChangeRegressor(BaseEstimator, RegressorMixin):
    """Learns how much tomorrow differs from today on a log scale, then converts back.

    Target used for fitting: log1p(PM2.5 at t+24h) - log1p(PM2.5 at t). Predicting the
    change keeps the model anchored to today's level, and the log scale stops rare
    extreme spikes from dominating the fit.
    """

    def __init__(self, estimator=None, anchor_col="pm25_lag_0h"):
        self.estimator = estimator
        self.anchor_col = anchor_col

    def fit(self, X, y):
        anchor = np.log1p(X[self.anchor_col].clip(lower=0).to_numpy())
        self.estimator_ = clone(self.estimator).fit(X, np.log1p(np.clip(y, 0, None)) - anchor)
        return self

    def predict(self, X):
        anchor = np.log1p(X[self.anchor_col].clip(lower=0).to_numpy())
        return np.expm1(anchor + self.estimator_.predict(X))


def split(frame: pd.DataFrame):
    t = frame["target_time"]
    train = frame[t < TRAIN_END]
    valid = frame[(t >= TRAIN_END) & (t < VALID_END)]
    test = frame[t >= VALID_END]
    return train, valid, test


def make_models(feature_sets: dict[str, list[str]]):
    gbm_params = dict(max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
                      min_samples_leaf=40, l2_regularization=1.0, random_state=42)
    return {
        "ridge_history": (make_pipeline(StandardScaler(), Ridge(alpha=1.0)), feature_sets["history"], {"alpha": 1.0}),
        "gbm_history": (HistGradientBoostingRegressor(**gbm_params), feature_sets["history"], gbm_params),
        "gbm_history_plus_weather": (HistGradientBoostingRegressor(**gbm_params), feature_sets["history_plus_weather"], gbm_params),
        # Round 2: same inputs, but predict the log-scale change from today
        "ridge_logchange": (LogChangeRegressor(make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
                            feature_sets["history"], {"alpha": 1.0, "target": "log_change"}),
        "gbm_logchange": (LogChangeRegressor(HistGradientBoostingRegressor(**gbm_params)),
                          feature_sets["history"], {**gbm_params, "target": "log_change"}),
        "gbm_logchange_plus_weather": (LogChangeRegressor(HistGradientBoostingRegressor(**gbm_params)),
                                       feature_sets["history_plus_weather"], {**gbm_params, "target": "log_change"}),
    }


def run_experiment(frame: pd.DataFrame, feature_sets: dict[str, list[str]]):
    """Returns the test frame with one prediction column per model, and fitted models."""
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)
    train, valid, test = split(frame)
    test = test.copy()
    sizes = {"train_rows": len(train), "valid_rows": len(valid), "test_rows": len(test)}

    # Baselines need no training
    baselines = {
        "persistence": test["pm25_lag_0h"],     # tomorrow = same hour today
        "mean_24h": test["pm25_mean_24h"],      # tomorrow = average of the last day
    }
    for name, pred in baselines.items():
        test[name] = pred
        with mlflow.start_run(run_name=name):
            mlflow.set_tag("kind", "baseline")
            mlflow.log_params(sizes)
            mlflow.log_metrics({f"test_{k}": v for k, v in metrics(test["target"], pred).items()})

    fitted = {}
    for name, (model, cols, params) in make_models(feature_sets).items():
        with mlflow.start_run(run_name=name):
            mlflow.set_tag("kind", "model")
            mlflow.log_params({**params, **sizes, "n_features": len(cols)})
            # Tune on train, check on validation, then refit on train+validation
            model.fit(train[cols], train["target"])
            mlflow.log_metrics({f"valid_{k}": v for k, v in metrics(valid["target"], model.predict(valid[cols])).items()})
            full = pd.concat([train, valid])
            model.fit(full[cols], full["target"])
            test[name] = model.predict(test[cols]).clip(min=0)
            mlflow.log_metrics({f"test_{k}": v for k, v in metrics(test["target"], test[name]).items()})
        fitted[name] = (model, cols)
    return test, fitted
