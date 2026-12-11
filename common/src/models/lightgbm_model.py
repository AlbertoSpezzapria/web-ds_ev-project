"""Tree model (L3): LightGBM, models A, B, A+X and B-X, for any country.

Shared by all countries. Usage (from the repository root), after baselines.py:
    .venv/bin/python common/src/models/lightgbm_model.py --country DE
(The file is not called lightgbm.py, or it would hide the lightgbm package.)

HOW LIGHTGBM WORKS
    Gradient boosting of decision trees: the first tree predicts the target
    with a few yes/no splits on the features (e.g. "cost_ev_100km fell last
    month?"); each next tree is fitted to the errors left by the previous ones,
    and the forecast is the sum of all trees (each scaled by the learning
    rate). It finds non-linear effects and interactions on its own, but it
    cannot extrapolate: it never predicts outside the range of the training
    targets. For this reason it predicts the STATIONARY target (a change, not
    the level), which is then added back to the last level.

INPUT
    <CC>/processed/<prefix>_model_dataset.parquet
        y      = the target in its stationary form, same month
                 (bev_share_diff1, phev_share_diff1, ...)
        inputs = lags 1-3 of every continuous feature, incentive dummies at
                 lag 0 (known in advance), month_sin/cos
    <CC>/interim/**/<prefix>_ev_monthly.parquet (shares in levels, to rebuild the level)

FEATURE SETS (config)
    A   history only: lags 1-3 of the target itself + month_sin/cos
    B   A + every exogenous feature: lags 1-3 of running costs and charging
        points, incentive and announced dummies at lag 0
    A+X A + ONE exogenous feature X (one config per feature)
    B-X B without feature X
    X is a feature with all its columns (e.g. cost_ev_100km = its lags 1-3, a
    dummy = its single lag-0 column), named without the transformation suffix. The lags of the OTHER targets are not
    used (OTHER_TARGETS_IN_B = False): B - A then measures only the exogenous
    factors. month_sin/cos are in every config: the calendar is part of the history.
    A+X and B-X are compared with A and B by the Clark-West test
    (evaluation.nested_tests): does X help alone, and is it needed in B?

EVALUATION (evaluation.py)
    Rolling origin, expanding window: for each origin T the model is fitted
    again on the rows up to T only and forecasts T + 1 (40 forecasts per
    target and config). The forecast of the change is turned back into a share
    in levels (evaluation.to_level) before scoring.
    Fixed hyperparameters, chosen before seeing the results (no tuning: with
    about 40-80 training rows a search would fit the noise). Small trees and
    many rows per leaf, against overfitting.

OUTPUTS (<CC>/results/)
    forecasts_lightgbm.(parquet|csv)  one row per forecast, config = A, B, A+X, B-X
    metrics_lightgbm.csv              mae, rmse, mase, error shape, bias, r2_oos, da,
                                      dm_stat, dm_p (see evaluation.compute_metrics)
    rolling_lightgbm.csv              RMSE over a moving 6-month window, configs A and B
    tests_lightgbm.csv                Diebold-Mariano against the seasonal naive
    selection_lightgbm.csv            Clark-West A vs A+X and B-X vs B, per feature
    importance_lightgbm.csv           share of the total gain of each feature in A
                                      and B over the 40 fits: mean, std, cv = std /
                                      mean, top3_share = % of fits where it is among
                                      the 3 most used (stability: a real relation
                                      keeps a similar weight when months are added)
"""
import argparse
import re

import lightgbm as lgb
import numpy as np
import pandas as pd

from evaluation import (FILE_PREFIX, HORIZON, REPO_DIR, TARGETS, load_model_dataset,
                        load_shares, origins, save_results, target_column, to_level)

MODEL_NAME = "lightgbm"
CALENDAR = ["month_sin", "month_cos"]
OTHER_TARGETS_IN_B = False

# Fixed hyperparameters (see the docstring). LightGBM's own training API is
# used (lgb.train), so scikit-learn is not needed.
N_TREES = 200                    # number of trees (boosting rounds)
PARAMS = {
    "objective": "regression",   # squared error
    "learning_rate": 0.05,       # weight of each tree
    "num_leaves": 4,             # at most 4 leaves per tree (2 levels of splits)
    "max_depth": 2,
    "min_data_in_leaf": 5,       # at least 5 months in each leaf
    "bagging_fraction": 0.8,     # each tree sees 80% of the months ...
    "bagging_freq": 1,
    "feature_fraction": 0.8,     # ... and 80% of the features
    "lambda_l2": 1.0,            # L2 penalty on the leaf values
    "seed": 42,
    "deterministic": True,
    "num_threads": 1,
    "verbose": -1,
}


# ------------------------------------------------------------------------------
# FEATURE SETS
# ------------------------------------------------------------------------------
def feature_groups(model_df: pd.DataFrame) -> dict[str, list[str]]:
    """Input columns grouped by feature: {"cost_ev_100km_diff1": [..._lag1, _lag2, _lag3],
    "incentive_bev_dummy": ["incentive_bev_dummy"], ...}."""
    groups = {}
    for col in model_df.columns:
        match = re.fullmatch(r"(.+)_lag\d+", col)
        if match:
            groups.setdefault(match.group(1), []).append(col)
        elif col.endswith("_dummy"):  # dummies: lag 0 only, one column
            groups[col] = [col]
    return groups


def feature_name(group: str) -> str:
    """Feature name without the transformation suffix: cost_ev_100km_diff1 -> cost_ev_100km."""
    return re.sub(r"_(level|diff\d)$", "", group)


def feature_sets(model_df: pd.DataFrame, target_col: str) -> dict[str, list[str]]:
    """Columns of the configs A, B, A+X and B-X for one target."""
    # A feature that never changes (e.g. the HEV grant dummy in Germany, always
    # 0) carries no information: it is left out, and gets no A+X / B-X config.
    groups = {g: cols for g, cols in feature_groups(model_df).items()
              if model_df[cols].nunique().max() > 1}
    is_target = lambda g: any(g.startswith(t + "_") for t in TARGETS)
    own = groups[target_col]
    exogenous = [c for g, cols in groups.items() if not is_target(g) for c in cols]
    others = [c for g, cols in groups.items() if is_target(g) and g != target_col for c in cols]

    a = own + CALENDAR
    b = a + exogenous + (others if OTHER_TARGETS_IN_B else [])
    sets = {"A": a, "B": b}
    for group, cols in groups.items():
        if is_target(group):
            continue
        name = feature_name(group)
        sets[f"A+{name}"] = a + cols
        sets[f"B-{name}"] = [c for c in b if c not in cols]
    return sets


# ------------------------------------------------------------------------------
# ROLLING-ORIGIN FORECASTS
# ------------------------------------------------------------------------------
def forecast_all(model_df: pd.DataFrame, shares: pd.DataFrame, country: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit and forecast for each target x config x origin; return forecasts and importances."""
    rows, importances = [], []
    for target in TARGETS:
        target_col, diff_order = target_column(model_df, target)
        for config, cols in feature_sets(model_df, target_col).items():
            for origin in origins(model_df.index, HORIZON):
                date = origin + pd.DateOffset(months=HORIZON)
                train = model_df[model_df.index <= origin]  # no look-ahead
                # The row of the forecast month: its inputs are lags (known at T)
                # and the calendar.
                x_new = model_df.loc[[date], cols]

                data = lgb.Dataset(train[cols], label=train[target_col])
                model = lgb.train(PARAMS, data, num_boost_round=N_TREES)
                pred = model.predict(x_new)[0]

                y_pred = to_level(pred, shares[target], origin, diff_order)
                y_true = shares.loc[date, target]
                rows.append({
                    "country": country, "target": target, "model": MODEL_NAME, "config": config,
                    "origin": origin, "date": date, "horizon": HORIZON,
                    "y_true": y_true, "y_pred": y_pred, "error": y_pred - y_true,
                })
                if config not in ("A", "B"):
                    continue
                gain = model.feature_importance(importance_type="gain")
                share = gain / gain.sum() if gain.sum() > 0 else np.zeros(len(cols))
                importances.append(pd.DataFrame({
                    "target": target, "config": config, "origin": origin, "feature": cols,
                    "gain_share": share,
                    # rank 1 = most used feature of this fit
                    "top3": pd.Series(share).rank(ascending=False, method="first") <= 3,
                }))

    importance = (pd.concat(importances)
                  .groupby(["target", "config", "feature"], sort=False)
                  .agg(gain_share=("gain_share", "mean"), gain_std=("gain_share", "std"),
                       top3_share=("top3", "mean"))
                  .reset_index())
    importance.insert(5, "gain_cv", importance["gain_std"] / importance["gain_share"])
    importance["top3_share"] *= 100
    importance = importance.sort_values(["target", "config", "gain_share"], ascending=[True, True, False])
    return pd.DataFrame(rows), importance


# ------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LightGBM forecasts, configs A, B, A+X and B-X.")
    parser.add_argument("--country", required=True, choices=sorted(FILE_PREFIX), help="country code, e.g. DE")
    args = parser.parse_args()

    model_df = load_model_dataset(args.country)
    shares = load_shares(args.country)
    forecasts, importance = forecast_all(model_df, shares, args.country)
    metrics = save_results(forecasts, args.country, MODEL_NAME)
    importance.round(4).to_csv(REPO_DIR / args.country / "results" / f"importance_{MODEL_NAME}.csv",
                               index=False)

    print(f"{args.country}: forecasts for {forecasts['date'].min():%Y-%m} to {forecasts['date'].max():%Y-%m}, "
          f"{forecasts['origin'].nunique()} origins")
    print(metrics[metrics["config"].isin(["A", "B"])].round(3).to_string(index=False))
    print("\nTop 5 features of config B (share of the gain):")
    top = importance[importance["config"] == "B"].groupby("target").head(5)
    print(top.round(3).to_string(index=False))
