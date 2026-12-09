"""Shared evaluation framework: every model uses these splits, metrics, tests and output format, so the results are comparable.

Imported by the model scripts in this folder, e.g. baselines.py:
    from evaluation import origins, save_results, ...

EVALUATION DESIGN (common/SCHEMA.md, "Model results")
- Selection period: forecasts only for months up to TRAIN_END. The 12 months
  after it are the final hold-out test, untouched until the final forecasts.
- Rolling origin with an expanding window: for each origin T (FIRST_ORIGIN ...
  TRAIN_END - h) a model may use the data up to T only, and forecasts T + h.
- Every forecast is stored and scored on the SHARE IN LEVELS (percentage
  points), whatever the model predicts internally (e.g. a difference), so
  models working on differences and on levels are compared on the same scale.

OUTPUT FORMAT (<CC>/results/)
    forecasts_<model>.(parquet|csv)  one row per forecast:
        country, target, model, config, origin, date, horizon, y_true, y_pred, error
        (error = y_pred - y_true; config = feature set, e.g. "A", "B",
         "A+cost_ev_100km", "B-cost_ev_100km"; "none" for the baselines)
    metrics_<model>.csv              one row per country x target x model x config:
        n, mae, rmse, mase
    tests_<model>.csv                every model except the baseline: Diebold-Mariano
        test against the seasonal naive (dm_stat, p; p < 0.05 = significantly better)
    selection_<model>.csv            models run with A+X / B-X configs: Clark-West tests
        of each feature (nested_tests), p-values corrected with Benjamini-Hochberg
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ------------------------------------------------------------------------------
# COMMON SETTINGS (the same for every model and country)
# ------------------------------------------------------------------------------
TRAIN_END = "2025-10-01"     # last month that can be forecast in the selection phase
FIRST_ORIGIN = "2022-06-01"  # first origin: about 3.5 years of data to learn from
HORIZON = 1                  # months ahead

TARGETS = ["bev_share", "phev_share", "hev_share"]

REPO_DIR = Path(__file__).resolve().parents[3]  # repository root
FILE_PREFIX = {"DE": "germany", "IT": "italy"}

FORECAST_COLS = ["country", "target", "model", "config", "origin", "date",
                 "horizon", "y_true", "y_pred", "error"]


# ------------------------------------------------------------------------------
# DATA AND SPLITS
# ------------------------------------------------------------------------------
def load_shares(country: str) -> pd.DataFrame:
    """Monthly shares in levels (percent), indexed by date: bev_share, phev_share, hev_share."""
    prefix = FILE_PREFIX[country]
    # Searched in the whole interim folder
    found = sorted((REPO_DIR / country / "interim").rglob(f"{prefix}_ev_monthly.parquet"))
    if not found:
        raise FileNotFoundError(f"{prefix}_ev_monthly.parquet not found under {country}/interim")
    df = pd.read_parquet(found[0])
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").sort_index()[TARGETS]


def origins(dates: pd.DatetimeIndex, horizon: int = HORIZON, last_target: str = TRAIN_END) -> list:
    """Forecast origins T: from FIRST_ORIGIN up to the last T whose T + horizon is <= last_target."""
    last_origin = pd.Timestamp(last_target) - pd.DateOffset(months=horizon)
    return [d for d in dates if pd.Timestamp(FIRST_ORIGIN) <= d <= last_origin]


def load_model_dataset(country: str) -> pd.DataFrame:
    """Model dataset of the country (stationary series and their lags), indexed by date."""
    path = REPO_DIR / country / "processed" / f"{FILE_PREFIX[country]}_model_dataset.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run the country's model dataset script first")
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").sort_index()


def target_column(model_df: pd.DataFrame, target: str) -> tuple[str, int]:
    """Column of the target (lag 0) in the model dataset and its order of differencing.

    The name carries the transformation chosen by the stationarity tests:
    bev_share_level (0), bev_share_diff1 (1), bev_share_diff2 (2).
    """
    for col in model_df.columns:
        if col.startswith(target + "_") and "_lag" not in col:
            suffix = col[len(target) + 1:]
            return col, 0 if suffix == "level" else int(suffix.removeprefix("diff"))
    raise KeyError(f"no column for {target} in the model dataset")


def to_level(pred: float, levels: pd.Series, origin: pd.Timestamp, diff_order: int) -> float:
    """Turn a forecast of the transformed target for origin + 1 into a share in levels.

    levels = the share in levels; only the months up to the origin T are read.
        d = 0: the forecast is already the level
        d = 1: y(T+1) = y(T) + forecast of the change
        d = 2: y(T+1) = y(T) + (y(T) - y(T-1)) + forecast of the change of the change
    """
    y_t = levels.loc[origin]
    if diff_order == 0:
        return pred
    if diff_order == 1:
        return y_t + pred
    y_t1 = levels.loc[origin - pd.DateOffset(months=1)]
    return y_t + (y_t - y_t1) + pred


# ------------------------------------------------------------------------------
# METRICS
# ------------------------------------------------------------------------------
def compute_metrics(forecasts: pd.DataFrame) -> pd.DataFrame:
    """MAE, RMSE and MASE for each country x target x model x config.

    MASE here = MAE of the model / MAE of the seasonal naive forecasts for the
    SAME months (< 1: better than repeating last year's value). It needs the
    seasonal naive forecasts of the same country, target and months, which
    baselines.py writes to forecasts_baselines.
    """
    keys = ["country", "target", "model", "config"]
    out = (forecasts.groupby(keys, sort=False)["error"]
           .agg(n="size", mae=lambda e: e.abs().mean(), rmse=lambda e: np.sqrt((e ** 2).mean()))
           .reset_index())

    # Seasonal naive MAE on the same months, per country and target.
    snaive_file = lambda c: REPO_DIR / c / "results" / "forecasts_baselines.parquet"
    snaive_parts = []
    for country in out["country"].unique():
        if forecasts["model"].eq("seasonal_naive").any():
            part = forecasts[(forecasts["country"] == country) & (forecasts["model"] == "seasonal_naive")]
        elif snaive_file(country).exists():
            part = pd.read_parquet(snaive_file(country)).query("model == 'seasonal_naive'")
        else:
            continue
        snaive_parts.append(part)
    if not snaive_parts:
        out["mase"] = np.nan
        return out
    snaive = pd.concat(snaive_parts)

    mase = []
    for _, row in out.iterrows():
        mine = forecasts[(forecasts[keys] == row[keys]).all(axis=1)]
        ref = snaive[(snaive["country"] == row["country"]) & (snaive["target"] == row["target"])]
        ref = ref[ref["date"].isin(mine["date"])]
        mase.append(row["mae"] / ref["error"].abs().mean() if len(ref) == len(mine) else np.nan)
    out["mase"] = mase
    return out


# ------------------------------------------------------------------------------
# TESTS ON FORECAST ERRORS (used by the add/remove-one-feature comparison)
# ------------------------------------------------------------------------------
def diebold_mariano(e_ref: np.ndarray, e_new: np.ndarray, horizon: int = HORIZON) -> tuple[float, float]:
    """Is the new model more accurate than the reference? One-sided DM test on squared errors.

    d_t = e_ref^2 - e_new^2 (> 0 when the new model is better). The variance of
    the mean of d allows for autocorrelation up to horizon - 1, and the
    Harvey-Leybourne-Newbold correction adapts the test to small samples
    (Student t with n - 1 degrees of freedom). Returns (statistic, p-value).
    """
    d = np.asarray(e_ref) ** 2 - np.asarray(e_new) ** 2
    n = len(d)
    d_c = d - d.mean()
    # Long-run variance: autocovariances up to lag horizon - 1.
    gamma = [np.sum(d_c[k:] * d_c[:n - k]) / n for k in range(horizon)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return np.nan, np.nan
    dm = d.mean() / np.sqrt(var)
    hln = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    stat = dm * hln
    return stat, 1 - stats.t.cdf(stat, df=n - 1)


def clark_west(y_true: np.ndarray, f_small: np.ndarray, f_big: np.ndarray) -> tuple[float, float]:
    """Does the bigger (nested) model forecast better than the smaller one? One-sided Clark-West test.

    For nested models (A inside A+X, B-X inside B) the plain DM test is too
    conservative: the bigger model pays for estimating extra parameters even
    when they are useful. Clark-West corrects the loss difference by that
    noise: f_t = e_small^2 - (e_big^2 - (f_small - f_big)^2), then a one-sided
    t-test of mean(f) > 0. Returns (statistic, p-value).
    """
    y, a, b = map(np.asarray, (y_true, f_small, f_big))
    f = (y - a) ** 2 - ((y - b) ** 2 - (a - b) ** 2)
    n = len(f)
    se = f.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return np.nan, np.nan
    stat = f.mean() / se
    return stat, 1 - stats.t.cdf(stat, df=n - 1)


def load_baseline(country: str) -> pd.DataFrame:
    """Seasonal naive forecasts of the country (written by baselines.py)."""
    path = REPO_DIR / country / "results" / "forecasts_baselines.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run baselines.py --country {country} first")
    return pd.read_parquet(path).query("model == 'seasonal_naive'")


def test_vs_baseline(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Diebold-Mariano test of each target x model x config against the seasonal naive.

    The two sets of errors are paired month by month (same target, same
    forecast month). The models are not nested in the seasonal naive, so the
    plain DM test applies. p < 0.05: significantly more accurate than the
    seasonal naive.
    """
    rows = []
    keys = ["country", "target", "model", "config"]
    for (country, target, model, config), mine in forecasts.groupby(keys, sort=False):
        ref = load_baseline(country).query("target == @target")
        pair = mine.merge(ref[["date", "error"]], on="date", suffixes=("", "_ref"))
        stat, p = diebold_mariano(pair["error_ref"].to_numpy(), pair["error"].to_numpy())
        rows.append({"country": country, "target": target, "model": model, "config": config,
                     "reference": "seasonal_naive", "n": len(pair), "dm_stat": stat, "p": p})
    return pd.DataFrame(rows)


def nested_tests(forecasts: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Clark-West tests of every feature X: A vs A+X (does X help alone?) and B-X vs B (is X needed in B?).

    One row per target x feature. In both tests the bigger model contains the
    smaller one, so Clark-West applies; a positive statistic means the bigger
    model forecasts better. The p-values are corrected with Benjamini-Hochberg
    within each test (all targets x features of the model), because many
    features are tested at once.

    evidence (the 2 x 2 reading, the selection rule is decided apart):
        both     helps alone AND needed in B: robust signal
        alone    helps alone, not needed in B: its information is also in other features
        in_B     needed in B only: useful together with other features
        none     no evidence
    """
    from statsmodels.stats.multitest import multipletests

    rows = []
    for (country, target, model), g in forecasts.groupby(["country", "target", "model"], sort=False):
        by_config = {c: d.sort_values("date").set_index("date") for c, d in g.groupby("config")}
        features = [c[2:] for c in by_config if c.startswith("A+")]
        for x in features:
            a, ax = by_config["A"], by_config[f"A+{x}"]
            bx, b = by_config[f"B-{x}"], by_config["B"]
            add_stat, add_p = clark_west(a["y_true"], a["y_pred"], ax["y_pred"])
            rem_stat, rem_p = clark_west(b["y_true"], bx["y_pred"], b["y_pred"])
            rows.append({
                "country": country, "target": target, "model": model, "feature": x,
                "mae_A": a["error"].abs().mean(), "mae_A+X": ax["error"].abs().mean(),
                "mae_B-X": bx["error"].abs().mean(), "mae_B": b["error"].abs().mean(),
                "cw_add_stat": add_stat, "cw_add_p": add_p,
                "cw_remove_stat": rem_stat, "cw_remove_p": rem_p,
            })
    out = pd.DataFrame(rows)
    for test in ("add", "remove"):
        p = out[f"cw_{test}_p"].fillna(1.0)
        out[f"cw_{test}_p_adj"] = multipletests(p, method="fdr_bh")[1]
    helps = out["cw_add_p_adj"] < alpha
    needed = out["cw_remove_p_adj"] < alpha
    out["evidence"] = np.select([helps & needed, helps, needed], ["both", "alone", "in_B"], "none")
    return out


# ------------------------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------------------------
def save_results(forecasts: pd.DataFrame, country: str, model_name: str) -> pd.DataFrame:
    """Write forecasts_<model>, metrics_<model> and tests_<model> to <CC>/results/; return the metrics."""
    out_dir = REPO_DIR / country / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    forecasts = forecasts[FORECAST_COLS].sort_values(["target", "model", "config", "date"])
    metrics = compute_metrics(forecasts)

    # Parquet for code, CSV for people and git diffs.
    forecasts.to_parquet(out_dir / f"forecasts_{model_name}.parquet", index=False)
    forecasts.round({"y_true": 4, "y_pred": 4, "error": 4}).to_csv(out_dir / f"forecasts_{model_name}.csv", index=False)

    # Every model except the baseline itself is tested against the baseline;
    # dm_stat and p are also added to the metrics, next to the errors.
    if model_name != "baselines":
        tests = test_vs_baseline(forecasts)
        tests.round(4).to_csv(out_dir / f"tests_{model_name}.csv", index=False)
        metrics = metrics.merge(tests[["country", "target", "model", "config", "dm_stat", "p"]],
                                on=["country", "target", "model", "config"])
    metrics.round(4).to_csv(out_dir / f"metrics_{model_name}.csv", index=False)
    # Models run with the A+X / B-X configs: Clark-West test of each feature.
    if forecasts["config"].str.startswith("A+").any():
        nested_tests(forecasts).round(4).to_csv(out_dir / f"selection_{model_name}.csv", index=False)
    return metrics
