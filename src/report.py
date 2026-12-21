"""Summary tables and charts for the README."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import DOCS_DIR
from src.evaluate import BAND_LABELS, add_band, by_group, metrics

LABELS = {
    "persistence": "Baseline: same as today",
    "mean_24h": "Baseline: last-24h average",
    "ridge_history": "Linear model",
    "gbm_history": "Gradient boosting",
    "gbm_history_plus_weather": "Gradient boosting + weather forecast",
    "ridge_logchange": "Linear model, log change",
    "gbm_logchange": "Gradient boosting, log change",
    "gbm_logchange_plus_weather": "Gradient boosting, log change + weather forecast",
}
COLORS = {"persistence": "#9ca3af", "mean_24h": "#d1d5db", "ridge_history": "#93c5fd",
          "gbm_history": "#2563eb", "gbm_history_plus_weather": "#b45309",
          "ridge_logchange": "#86efac", "gbm_logchange": "#16a34a", "gbm_logchange_plus_weather": "#7c2d12"}


def summary_table(test: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    base = metrics(test["target"], test["persistence"])["mae"]
    rows = []
    for m in models:
        r = metrics(test["target"], test[m])
        rows.append({"model": LABELS[m], "mae": r["mae"], "rmse": r["rmse"], "bias": r["bias"],
                     "r2": r["r2"], "mae_vs_baseline_pct": 100 * (1 - r["mae"] / base)})
    return pd.DataFrame(rows).round(2)


def chart_overall(summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.6))
    order = summary.sort_values("mae", ascending=False)
    key_for = {v: k for k, v in LABELS.items()}
    colors = [COLORS[key_for[lbl]] for lbl in order["model"]]
    ax.barh(order["model"], order["mae"], color=colors)
    for i, v in enumerate(order["mae"]):
        ax.text(v, i, f" {v:.1f}", va="center", fontsize=9)
    ax.set_xlabel("Mean absolute error, test period (µg/m³) — lower is better")
    ax.set_title("24-hour-ahead PM2.5 forecast error, Nov–Dec 2026")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(DOCS_DIR / "forecast_error_by_model.png", dpi=150)
    plt.close(fig)


def chart_city(by_city: pd.DataFrame, best: str) -> None:
    piv = by_city.pivot(index="city", columns="model", values="mae")[["persistence", best]]
    piv = piv.sort_values("persistence")
    fig, ax = plt.subplots(figsize=(8, 4))
    y = range(len(piv))
    ax.barh([i + 0.2 for i in y], piv["persistence"], height=0.4, color=COLORS["persistence"], label=LABELS["persistence"])
    ax.barh([i - 0.2 for i in y], piv[best], height=0.4, color=COLORS[best], label=LABELS[best])
    ax.set_yticks(list(y), piv.index)
    ax.set_xlabel("Mean absolute error (µg/m³)")
    ax.set_title("Forecast error by city, test period")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(DOCS_DIR / "forecast_error_by_city.png", dpi=150)
    plt.close(fig)


def chart_band(by_band: pd.DataFrame, best: str) -> None:
    piv = by_band.pivot(index="pollution_band", columns="model", values="bias")[["persistence", best]]
    piv = piv.reindex([b for b in BAND_LABELS if b in piv.index])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = range(len(piv))
    ax.bar([i - 0.2 for i in x], piv["persistence"], width=0.4, color=COLORS["persistence"], label=LABELS["persistence"])
    ax.bar([i + 0.2 for i in x], piv[best], width=0.4, color=COLORS[best], label=LABELS[best])
    ax.axhline(0, color="#1f2937", linewidth=0.8)
    ax.set_xticks(list(x), [str(b) for b in piv.index])
    ax.set_xlabel("Actual PM2.5 at the target hour (µg/m³)")
    ax.set_ylabel("Average error (µg/m³)\nabove 0 = over-forecast")
    ax.set_title("Where the forecast fails: bias by pollution level")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(DOCS_DIR / "forecast_bias_by_level.png", dpi=150)
    plt.close(fig)


def chart_timeline(test: pd.DataFrame, best: str, city: str = "Lahore") -> None:
    part = test[test["city"] == city].sort_values("target_time")
    part = part[part["target_time"] >= part["target_time"].max() - pd.Timedelta(days=21)]  # last 3 weeks
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(part["target_time"], part["target"], color="#111827", linewidth=1.2, label="Actual")
    ax.plot(part["target_time"], part["persistence"], color=COLORS["persistence"], linewidth=0.9, label=LABELS["persistence"])
    ax.plot(part["target_time"], part[best], color=COLORS[best], linewidth=1.1, label=LABELS[best])
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.set_title(f"{city}: actual PM2.5 against 24-hour-ahead forecasts, last 3 weeks of test period")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(DOCS_DIR / "forecast_timeline_lahore.png", dpi=150)
    plt.close(fig)


def chart_importance(model, cols: list[str], test: pd.DataFrame, top: int = 12) -> pd.DataFrame:
    sample = test.sample(min(len(test), 4000), random_state=42)
    res = permutation_importance(model, sample[cols], sample["target"], n_repeats=5,
                                 random_state=42, scoring="neg_mean_absolute_error")
    imp = pd.DataFrame({"feature": cols, "mae_increase": res.importances_mean})
    imp = imp.sort_values("mae_increase", ascending=False).head(top)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(imp["feature"][::-1], imp["mae_increase"][::-1], color="#2563eb")
    ax.set_xlabel("Increase in error when the feature is shuffled (µg/m³)")
    ax.set_title("What the model relies on most")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(DOCS_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)
    return imp


def write_report(test: pd.DataFrame, fitted: dict) -> pd.DataFrame:
    DOCS_DIR.mkdir(exist_ok=True)
    models = list(LABELS)
    summary = summary_table(test, models)
    summary.to_csv(DOCS_DIR / "summary.csv", index=False)

    # Best realistic model = lowest error without perfect future weather
    realistic = ["ridge_history", "gbm_history", "ridge_logchange", "gbm_logchange"]
    best = min(realistic, key=lambda m: metrics(test["target"], test[m])["mae"])

    by_city = by_group(test, models, "city")
    by_city.round(2).to_csv(DOCS_DIR / "by_city.csv", index=False)
    by_band = by_group(add_band(test), models, "pollution_band")
    by_band.round(2).to_csv(DOCS_DIR / "by_pollution_level.csv", index=False)

    chart_overall(summary)
    chart_city(by_city, best)
    chart_band(by_band, best)
    chart_timeline(test, best)
    model, cols = fitted[best]
    imp = chart_importance(model, cols, test)
    imp.round(2).to_csv(DOCS_DIR / "feature_importance.csv", index=False)

    print("\n== Overall, test period ==")
    print(summary.to_string(index=False))
    print(f"\nBest realistic model: {LABELS[best]}")
    print("\n== MAE by city ==")
    print(by_city.pivot(index="city", columns="model", values="mae").round(1)[models].to_string())
    print("\n== Bias by actual pollution level (positive = over-forecast) ==")
    band_table = by_band.pivot(index="pollution_band", columns="model", values="bias").round(1)[models]
    print(band_table.reindex([b for b in BAND_LABELS if b in band_table.index]).to_string())
    print("\n== Top features ==")
    print(imp.round(2).to_string(index=False))
    return summary
