"""Reference model (L0): seasonal naive, for any country.

Shared by all countries. Usage (from the repository root):
    .venv/bin/python common/src/models/baselines.py --country DE
    .venv/bin/python common/src/models/baselines.py --country IT

WHY
    The model every other model has to beat. It uses only the past of the
    target itself: no features, no fitting, no choices. It is also the
    denominator of the MASE and the reference of the Diebold-Mariano test of
    every other model (evaluation.py), so this script must run first.
    One baseline only (decided with the project partner): one model per family
    keeps the comparison short and easy to read.

INPUT
    <CC>/interim/**/<prefix>_ev_monthly.parquet: monthly shares in LEVELS
    (percent), bev_share, phev_share, hev_share.

FORECAST (origin T = last month the model may see, h = months ahead)
    seasonal_naive   y(T+h) = y(T+h-12)
                     "next month is like the same month one year ago"

EVALUATION (evaluation.py)
    Rolling origin, expanding window: one forecast per origin from
    FIRST_ORIGIN to TRAIN_END - h, i.e. 40 forecasts per target. The 12
    hold-out months after TRAIN_END are not touched.

OUTPUTS (<CC>/results/)
    forecasts_baselines.(parquet|csv)  one row per forecast (config = "none")
    metrics_baselines.csv              n, mae, rmse, mase per target
                                       (MASE = 1 by definition)
"""
import argparse

import pandas as pd

from evaluation import FILE_PREFIX, HORIZON, TARGETS, load_shares, origins, save_results

MODEL_NAME = "baselines"
SEASON = 12  # months in a year


def seasonal_naive(history: pd.Series, h: int) -> float:
    """Value of the same calendar month one year before the forecast month.

    history ends at the origin T (included). The forecast month is T + h; one
    year before it is T + h - 12, at position -SEASON + h - 1 from the end
    (always in the history, because h <= SEASON).
    """
    return history.iloc[-SEASON + h - 1]


def forecast_all(shares: pd.DataFrame, country: str, horizon: int = HORIZON) -> pd.DataFrame:
    """One forecast per target x origin, with the data up to the origin only."""
    rows = []
    for target in TARGETS:
        series = shares[target].dropna()
        for origin in origins(series.index, horizon):
            history = series[series.index <= origin]  # no look-ahead
            date = origin + pd.DateOffset(months=horizon)
            y_true = series.get(date)
            if y_true is None:
                continue
            y_pred = seasonal_naive(history, horizon)
            rows.append({
                "country": country, "target": target, "model": "seasonal_naive", "config": "none",
                "origin": origin, "date": date, "horizon": horizon,
                "y_true": y_true, "y_pred": y_pred, "error": y_pred - y_true,
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seasonal naive forecasts.")
    parser.add_argument("--country", required=True, choices=sorted(FILE_PREFIX), help="country code, e.g. DE")
    args = parser.parse_args()

    shares = load_shares(args.country)
    forecasts = forecast_all(shares, args.country)
    metrics = save_results(forecasts, args.country, MODEL_NAME)

    print(f"{args.country}: forecasts for {forecasts['date'].min():%Y-%m} to {forecasts['date'].max():%Y-%m}, "
          f"h = {HORIZON}, {forecasts['origin'].nunique()} origins")
    print(metrics.round(3).to_string(index=False))
