"""Reference models (L0): naive, seasonal naive and drift, for any country.

Shared by all countries. Usage (from the repository root):
    .venv/bin/python common/src/models/baselines.py --country DE
    .venv/bin/python common/src/models/baselines.py --country IT

WHY
    Every other model aims to beat these three to be worth anything. They use
    only the past of the target itself, no features, no fitting. The seasonal
    naive is also the denominator of the MASE of every other model
    (evaluation.compute_metrics).

INPUT
    <CC>/interim/**/<prefix>_ev_monthly.parquet: monthly shares in LEVELS
    (percent), bev_share, phev_share, hev_share.

THE THREE FORECASTS (origin T = last month the model may see, h = months ahead)
    naive            y(T+h) = y(T)
                     "next month is like this month"
    seasonal_naive   y(T+h) = y(T+h-12)
                     "next month is like the same month one year ago"
    drift            y(T+h) = y(T) + h * (y(T) - y(first)) / (n - 1)
                     the line through the first and the last observation,
                     extended: the average monthly change so far continues

EVALUATION (evaluation.py)
    Rolling origin, expanding window: one forecast per origin from
    FIRST_ORIGIN to TRAIN_END - h, i.e. about 40 forecasts per target. The
    12 hold-out months after TRAIN_END are not touched.

OUTPUTS (<CC>/results/)
    forecasts_baselines.(parquet|csv)  one row per forecast (config = "none")
    metrics_baselines.csv              n, mae, rmse, mase per target x model
                                       (MASE of seasonal_naive = 1 by definition)
"""
import argparse

import pandas as pd

from evaluation import FILE_PREFIX, HORIZON, TARGETS, load_shares, origins, save_results

MODEL_NAME = "baselines"
SEASON = 12  # months in a year


# ------------------------------------------------------------------------------
# THE THREE FORECASTS
# Each function receives only the history up to the origin T (included).
# ------------------------------------------------------------------------------
def naive(history: pd.Series, h: int) -> float:
    """Last observed value."""
    return history.iloc[-1]


def seasonal_naive(history: pd.Series, h: int) -> float:
    """Value of the same calendar month one year before the forecast month."""
    # The forecast month is T + h; one year before it is position -SEASON + h
    # from the end (h <= SEASON, so it is always in the history).
    return history.iloc[-SEASON + h - 1]


def drift(history: pd.Series, h: int) -> float:
    """Last value plus h times the average monthly change since the first month."""
    slope = (history.iloc[-1] - history.iloc[0]) / (len(history) - 1)
    return history.iloc[-1] + h * slope


MODELS = {"naive": naive, "seasonal_naive": seasonal_naive, "drift": drift}


# ------------------------------------------------------------------------------
# ROLLING-ORIGIN FORECASTS
# ------------------------------------------------------------------------------
def forecast_all(shares: pd.DataFrame, country: str, horizon: int = HORIZON) -> pd.DataFrame:
    """One forecast per target x model x origin, with the data up to the origin only."""
    rows = []
    for target in TARGETS:
        series = shares[target].dropna()
        for origin in origins(series.index, horizon):
            history = series[series.index <= origin]  # no look-ahead
            date = origin + pd.DateOffset(months=horizon)
            y_true = series.get(date)
            if y_true is None:
                continue
            for name, model in MODELS.items():
                y_pred = model(history, horizon)
                rows.append({
                    "country": country, "target": target, "model": name, "config": "none",
                    "origin": origin, "date": date, "horizon": horizon,
                    "y_true": y_true, "y_pred": y_pred, "error": y_pred - y_true,
                })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Naive, seasonal naive and drift forecasts.")
    parser.add_argument("--country", required=True, choices=sorted(FILE_PREFIX), help="country code, e.g. DE")
    args = parser.parse_args()

    shares = load_shares(args.country)
    forecasts = forecast_all(shares, args.country)
    metrics = save_results(forecasts, args.country, MODEL_NAME)

    print(f"{args.country}: forecasts for {forecasts['date'].min():%Y-%m} to {forecasts['date'].max():%Y-%m}, "
          f"h = {HORIZON}, {forecasts['origin'].nunique()} origins")
    print(metrics.round(3).to_string(index=False))
