"""Linear regularized model (L2/L1): ElasticNet, models A, B, A+X and B-X, for any country.

Shared by all countries. Can be executed directly via the VS Code Run button
(defaults to IT) or from terminal:
    .venv/bin/python common/src/models/elasticnet_model.py --country DE

HOW ELASTICNET WORKS
    Regularized linear regression combining L1 (Lasso, which sets weak feature
    weights to exact zero) and L2 (Ridge, which shrinks correlated features
    together). Inside every rolling origin T, features are standardized with
    StandardScaler (fit on train <= T only, transform on T + 1) and
    hyperparameters (alpha, l1_ratio) are selected via TimeSeriesSplit(n_splits=5)
    to prevent look-ahead bias. It predicts the STATIONARY target (a change),
    which is turned back into a share in levels via evaluation.to_level.
"""
import argparse
import re
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluation import (FILE_PREFIX, HORIZON, REPO_DIR, TARGETS, load_model_dataset,
                        load_shares, origins, save_results, target_column, to_level)

warnings.filterwarnings("ignore", category=ConvergenceWarning)

MODEL_NAME = "elasticnet"
CALENDAR = ["month_sin", "month_cos"]
OTHER_TARGETS_IN_B = False

# Hyperparameter grid for ElasticNetCV (evaluated strictly with TimeSeriesSplit)
L1_RATIOS = [0.2, 0.5, 0.8, 1.0]
ALPHAS = np.logspace(-3, 2, 25)
N_SPLITS = 5


# ------------------------------------------------------------------------------
# FEATURE SETS
# ------------------------------------------------------------------------------
def feature_groups(model_df: pd.DataFrame) -> dict[str, list[str]]:
    """Input columns grouped by feature (lags 1-3 grouped under base feature name)."""
    groups = {}
    for col in model_df.columns:
        match = re.fullmatch(r"(.+)_lag\d+", col)
        if match:
            groups.setdefault(match.group(1), []).append(col)
        elif col.endswith("_dummy"):
            groups[col] = [col]
    return groups


def feature_name(group: str) -> str:
    """Feature name without the transformation suffix: cost_ev_100km_diff1 -> cost_ev_100km."""
    return re.sub(r"_(level|diff\d)$", "", group)


def feature_sets(model_df: pd.DataFrame, target_col: str) -> dict[str, list[str]]:
    """Columns of the configs A, B, A+X and B-X for one target."""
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


def build_estimator():
    """Pipeline with in-fold StandardScaler and time-series cross-validated ElasticNet."""
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    return make_pipeline(
        StandardScaler(),
        ElasticNetCV(
            l1_ratio=L1_RATIOS,
            alphas=ALPHAS,
            cv=tscv,
            max_iter=10000,
            n_jobs=1,  # parallelism is handled at the outer (target x config) level
            random_state=42,
        ),
    )


def _run_target_config(
    model_df: pd.DataFrame,
    shares: pd.DataFrame,
    country: str,
    target: str,
    target_col: str,
    diff_order: int,
    config: str,
    cols: list[str],
    origin_dates: list[pd.Timestamp],
) -> tuple[list[dict], list[pd.DataFrame]]:
    """Run rolling-origin forecasts for a single (target, config) pair."""
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    rows, coef_rows = [], []
    y_series = shares[target]

    for origin in origin_dates:
        date = origin + pd.DateOffset(months=HORIZON)
        train = model_df[model_df.index <= origin]
        x_new = model_df.loc[[date], cols]

        pipe = build_estimator()
        pipe.fit(train[cols], train[target_col])
        pred = float(pipe.predict(x_new)[0])

        y_pred = to_level(pred, y_series, origin, diff_order)
        y_true = y_series.loc[date]
        rows.append({
            "country": country, "target": target, "model": MODEL_NAME, "config": config,
            "origin": origin, "date": date, "horizon": HORIZON,
            "y_true": y_true, "y_pred": y_pred, "error": y_pred - y_true,
        })

        if config in ("A", "B"):
            coefs = pipe.named_steps["elasticnetcv"].coef_
            abs_coefs = np.abs(coefs)
            coef_rows.append(pd.DataFrame({
                "target": target, "config": config, "origin": origin, "feature": cols,
                "coef": coefs,
                "abs_coef": abs_coefs,
                "nonzero": abs_coefs > 1e-8,
                "top3": pd.Series(abs_coefs).rank(ascending=False, method="first") <= 3,
            }))

    return rows, coef_rows


# ------------------------------------------------------------------------------
# ROLLING-ORIGIN FORECASTS (PARALLELIZED)
# ------------------------------------------------------------------------------
def forecast_all(model_df: pd.DataFrame, shares: pd.DataFrame, country: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit and forecast in parallel across all (target x config) tasks."""
    origin_dates = origins(model_df.index, HORIZON)
    tasks = []
    for target in TARGETS:
        target_col, diff_order = target_column(model_df, target)
        for config, cols in feature_sets(model_df, target_col).items():
            tasks.append((target, target_col, diff_order, config, cols))

    results = Parallel(n_jobs=-1)(
        delayed(_run_target_config)(
            model_df, shares, country, target, target_col, diff_order, config, cols, origin_dates
        )
        for target, target_col, diff_order, config, cols in tasks
    )

    all_rows = [r for rows, _ in results for r in rows]
    all_coefs = [c for _, coef_rows in results for c in coef_rows]

    coefs = pd.concat(all_coefs)
    # Sign stability: share of the fits with a non-zero coefficient whose sign
    # is opposite to the sign of the mean coefficient (0 = always the same sign).
    mean_sign = np.sign(coefs.groupby(["target", "config", "feature"])["coef"].transform("mean"))
    coefs["flipped"] = np.where(coefs["nonzero"], np.sign(coefs["coef"]) != mean_sign, np.nan)
    coef_summary = (
        coefs
        .groupby(["target", "config", "feature"], sort=False)
        .agg(
            coef_mean=("coef", "mean"),
            coef_std=("coef", "std"),
            abs_coef_mean=("abs_coef", "mean"),
            nonzero_share=("nonzero", "mean"),
            top3_share=("top3", "mean"),
            sign_flip_share=("flipped", "mean"),
        )
        .reset_index()
    )
    coef_summary.insert(
        5,
        "coef_cv",
        np.where(coef_summary["abs_coef_mean"] > 0, coef_summary["coef_std"] / coef_summary["abs_coef_mean"], np.nan),
    )
    coef_summary["nonzero_share"] *= 100
    coef_summary["top3_share"] *= 100
    coef_summary["sign_flip_share"] *= 100
    coef_summary = coef_summary.sort_values(["target", "config", "abs_coef_mean"], ascending=[True, True, False])
    return pd.DataFrame(all_rows), coef_summary


# ------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ElasticNet forecasts, configs A, B, A+X and B-X.")
    parser.add_argument("--country", default="IT", choices=sorted(FILE_PREFIX), help="country code (default: IT)")
    args = parser.parse_args()

    model_df = load_model_dataset(args.country)
    shares = load_shares(args.country)
    forecasts, coefs = forecast_all(model_df, shares, args.country)
    metrics = save_results(forecasts, args.country, MODEL_NAME)
    coefs.round(4).to_csv(REPO_DIR / args.country / "results" / f"coefficients_{MODEL_NAME}.csv", index=False)

    print(f"{args.country}: forecasts for {forecasts['date'].min():%Y-%m} to {forecasts['date'].max():%Y-%m}, "
          f"{forecasts['origin'].nunique()} origins")
    print(metrics[metrics["config"].isin(["A", "B"])].round(3).to_string(index=False))
    print("\nTop 5 features of config B (mean standardized |coef|):")
    top = coefs[coefs["config"] == "B"].groupby("target").head(5)
    print(top.round(3).to_string(index=False))