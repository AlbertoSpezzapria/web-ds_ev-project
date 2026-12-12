"""Shared evaluation framework: every model uses these splits, metrics, tests and output format, so the results are comparable.

Imported by the model scripts in this folder, e.g. baselines.py:
    from evaluation import origins, save_results, ...

EVALUATION DESIGN (common/SCHEMA.md, "Model results")
- All the months are used (decided with the partner: no hold-out period).
- Rolling origin with an expanding window: for each origin T (FIRST_ORIGIN ...
  LAST_MONTH - h) a model may use the data up to T only, and forecasts T + h
  (h = 1: 52 forecasts per target, 2022-07 to 2026-10).
- Every forecast is stored and scored on the SHARE IN LEVELS (percentage
  points), whatever the model predicts internally (e.g. a difference), so
  models working on differences and on levels are compared on the same scale.

OUTPUT FORMAT (<CC>/results/)
    forecasts_<model>.(parquet|csv)  one row per forecast:
        country, target, model, config, origin, date, horizon, y_true, y_pred, error
        (error = y_pred - y_true; config = feature set, e.g. "A", "B",
         "A+cost_ev_100km", "B-cost_ev_100km"; "none" for the baselines)
    metrics_<model>.csv              one row per country x target x model x config:
        n, mae, rmse, mase                    accuracy
        rmse_mae, sigma_mad, std_mad          shape of the errors (few big misses or steady noise?)
        bias, bias_p                          systematic over/under-forecast
        r2_oos, r2_oos_p                      better than the mean change (random walk + drift)?
        da, da_p                              direction of the change guessed right?
        dm_abs_stat, dm_abs_p, dm_stat, dm_p  every model except the baseline: Diebold-Mariano
                                              against the seasonal naive, absolute (main)
                                              and squared errors
        (definitions in compute_metrics)
    tests_<model>.csv                every model except the baseline: Diebold-Mariano
        test against the seasonal naive on absolute (dm_abs_stat, dm_abs_p, main) and
        squared errors (dm_stat, dm_p); p < 0.05 = significantly better
    rolling_<model>.csv              RMSE over a moving window of ROLLING_WINDOW months
        (main configs only), to see WHEN a model misses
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
LAST_MONTH = "2026-10-01"    # last month of data: the last month forecast
FIRST_ORIGIN = "2022-06-01"  # first origin: about 3.5 years of data to learn from
HORIZON = 1                  # months ahead
ROLLING_WINDOW = 6           # months in the rolling RMSE
MAD_TO_SIGMA = 1.4826        # MAD x 1.4826 = standard deviation, for normal data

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


def origins(dates: pd.DatetimeIndex, horizon: int = HORIZON, last_target: str = LAST_MONTH) -> list:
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
def add_reference_levels(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Add y_origin = share at the origin T, and y_drift = y(T) + mean monthly change up to T.

    y_drift is the "random walk with drift" forecast: the historical mean of
    the change (the target is modelled in 1st differences), recomputed at each
    origin with the months up to T only (Campbell-Thompson). It is the
    benchmark of R2_OOS.
    """
    parts = []
    for country, g in forecasts.groupby("country", sort=False):
        shares = load_shares(country)
        g = g.copy()
        g["y_origin"] = [shares.loc[o, t] for o, t in zip(g["origin"], g["target"])]
        g["y_drift"] = [shares.loc[o, t] + shares.loc[:o, t].diff().mean()
                        for o, t in zip(g["origin"], g["target"])]
        parts.append(g)
    return pd.concat(parts)


def newey_west_mean_test(x: np.ndarray) -> tuple[float, float]:
    """Two-sided t-test of mean(x) = 0 with Newey-West (HAC) standard errors.

    Monthly errors are autocorrelated: the plain t-test would understate the
    uncertainty. Bartlett weights up to L = floor(4 (n/100)^(2/9)) lags
    (L = 3 with 52 forecasts). Returns (statistic, p-value).
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    x_c = x - x.mean()
    lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    lrv = np.sum(x_c ** 2) / n
    for k in range(1, lags + 1):
        lrv += 2 * (1 - k / (lags + 1)) * np.sum(x_c[k:] * x_c[:-k]) / n
    if lrv <= 0:
        return np.nan, np.nan
    stat = x.mean() / np.sqrt(lrv / n)
    return stat, 2 * (1 - stats.t.cdf(abs(stat), df=n - 1))


def pesaran_timmermann(actual: np.ndarray, predicted: np.ndarray) -> tuple[float, float]:
    """Is the direction of the change predicted better than by chance? One-sided Pesaran-Timmermann test.

    The hit rate is compared with the rate expected if forecasts and outcomes
    were independent, given how often each goes up. Comparing with 50% would
    reward a model that always says "up" in a market that mostly grows.
    Returns (statistic, p-value); NaN when the forecasts or the outcomes
    always go the same way.
    """
    up_y, up_x = np.asarray(actual) > 0, np.asarray(predicted) > 0
    n = len(up_y)
    hit = np.mean(up_y == up_x)
    py, px = up_y.mean(), up_x.mean()
    p_star = py * px + (1 - py) * (1 - px)
    var_hit = p_star * (1 - p_star) / n
    var_star = ((2 * py - 1) ** 2 * px * (1 - px) / n + (2 * px - 1) ** 2 * py * (1 - py) / n
                + 4 * py * px * (1 - py) * (1 - px) / n ** 2)
    if var_hit - var_star <= 0:
        return np.nan, np.nan
    stat = (hit - p_star) / np.sqrt(var_hit - var_star)
    return stat, 1 - stats.norm.cdf(stat)


def error_metrics(g: pd.DataFrame) -> dict:
    """All the metrics of one country x target x model x config (see compute_metrics)."""
    e = g["error"].to_numpy()                    # y_pred - y_true
    mae, rmse = np.abs(e).mean(), np.sqrt((e ** 2).mean())
    sigma_mad = MAD_TO_SIGMA * np.median(np.abs(e - np.median(e)))
    bias_stat, bias_p = newey_west_mean_test(e)
    sse_drift = ((g["y_true"] - g["y_drift"]) ** 2).sum()
    _, r2_p = clark_west(g["y_true"], g["y_drift"], g["y_pred"])
    actual = (g["y_true"] - g["y_origin"]).to_numpy()
    predicted = (g["y_pred"] - g["y_origin"]).to_numpy()
    _, da_p = pesaran_timmermann(actual, predicted)
    return {
        "n": len(e), "mae": mae, "rmse": rmse,
        "rmse_mae": rmse / mae if mae > 0 else np.nan,
        "sigma_mad": sigma_mad,
        "std_mad": e.std(ddof=1) / sigma_mad if sigma_mad > 0 else np.nan,
        "bias": e.mean(), "bias_p": bias_p,
        "r2_oos": 1 - (e ** 2).sum() / sse_drift if sse_drift > 0 else np.nan,
        "r2_oos_p": r2_p,
        "da": 100 * np.mean(np.sign(actual) == np.sign(predicted)),
        "da_p": da_p,
    }


def compute_metrics(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Metrics of each country x target x model x config, all on the share in levels.

    error = y_pred - y_true (> 0: over-forecast). Accuracy:
        mae, rmse    in percentage points of share
        mase         MAE / MAE of the seasonal naive on the SAME months (< 1: better
                     than last year's value; needs forecasts_baselines)
    Shape of the errors:
        rmse_mae     RMSE / MAE: about 1.25 for steady normal errors, well above
                     (> 1.5) when a few big misses dominate
        sigma_mad    robust spread of the errors: 1.4826 x median |e - median(e)|,
                     on the scale of a standard deviation but blind to the few
                     extreme months
        std_mad      standard deviation / sigma_mad: about 1 for steady noise, >> 1
                     when a few months inflate the variance
    Systematic error:
        bias         mean error (> 0 over-forecast, < 0 under-forecast)
        bias_p       two-sided Newey-West t-test of bias = 0
    Signal:
        r2_oos       1 - SSE model / SSE of the random walk with drift (y(T) + mean
                     change up to T; Campbell-Thompson). > 0: the model finds more
                     than the average trend; <= 0: no usable signal
        r2_oos_p     one-sided Clark-West test of r2_oos > 0 (the drift forecast is
                     nested in the models that use the past of the target)
        da           % of months where the direction of the change y(T+1) - y(T)
                     is guessed right
        da_p         one-sided Pesaran-Timmermann test: better than chance, given
                     how often the share goes up
    """
    keys = ["country", "target", "model", "config"]
    forecasts = add_reference_levels(forecasts)
    out = pd.DataFrame([{**dict(zip(keys, k)), **error_metrics(g.sort_values("date"))}
                        for k, g in forecasts.groupby(keys, sort=False)])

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
        out.insert(out.columns.get_loc("rmse") + 1, "mase", np.nan)
        return out
    snaive = pd.concat(snaive_parts)

    mase = []
    for _, row in out.iterrows():
        mine = forecasts[(forecasts[keys] == row[keys]).all(axis=1)]
        ref = snaive[(snaive["country"] == row["country"]) & (snaive["target"] == row["target"])]
        ref = ref[ref["date"].isin(mine["date"])]
        mase.append(row["mae"] / ref["error"].abs().mean() if len(ref) == len(mine) else np.nan)
    out.insert(out.columns.get_loc("rmse") + 1, "mase", mase)
    return out


def rolling_rmse(forecasts: pd.DataFrame, window: int = ROLLING_WINDOW) -> pd.DataFrame:
    """RMSE over the last `window` forecasts, for each month: when does a model miss?

    Only the main configs (not A+X / B-X). date = last month of the window.
    The windows overlap, so the values are correlated: a picture, not a test.
    A flat line = steady errors; a peak = the months that break the model
    (e.g. an incentive change); a rising line = the market is changing.
    """
    keys = ["country", "target", "model", "config"]
    main = forecasts[~forecasts["config"].str.contains(r"[+-]", regex=True)]
    rows = []
    for k, g in main.sort_values("date").groupby(keys, sort=False):
        r = np.sqrt((g["error"] ** 2).rolling(window).mean())
        rows.append(pd.DataFrame({**dict(zip(keys, k)), "date": g["date"].to_numpy(),
                                  "rolling_rmse": r.to_numpy()}).dropna())
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------------------
# TESTS ON FORECAST ERRORS (used by the add/remove-one-feature comparison)
# ------------------------------------------------------------------------------
def diebold_mariano(e_ref: np.ndarray, e_new: np.ndarray, horizon: int = HORIZON,
                    loss: str = "squared") -> tuple[float, float]:
    """Is the new model more accurate than the reference? One-sided DM test.

    loss = "squared": d_t = e_ref^2 - e_new^2; loss = "absolute": d_t = |e_ref| - |e_new|
    (> 0 when the new model is better). The test holds for any loss: its
    assumptions are on d_t (stationary, finite variance), not on the errors.
    With a few extreme months the squared loss is dominated by them, and the
    absolute loss (the same as MAE and MASE) tests the ordinary months too. The variance of
    the mean of d allows for autocorrelation up to horizon - 1, and the
    Harvey-Leybourne-Newbold correction adapts the test to small samples
    (Student t with n - 1 degrees of freedom). Returns (statistic, p-value).
    """
    e_ref, e_new = np.asarray(e_ref), np.asarray(e_new)
    if loss == "squared":
        d = e_ref ** 2 - e_new ** 2
    elif loss == "absolute":
        d = np.abs(e_ref) - np.abs(e_new)
    else:
        raise ValueError(f"unknown loss {loss!r}")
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
    plain DM test applies. Two losses:
        dm_abs_stat, dm_abs_p   absolute errors: the main test, consistent with
                                MAE / MASE and robust to the few shock months
        dm_stat, dm_p           squared errors: the check, dominated by those months
    p < 0.05: significantly more accurate than the seasonal naive.
    """
    rows = []
    keys = ["country", "target", "model", "config"]
    for (country, target, model, config), mine in forecasts.groupby(keys, sort=False):
        ref = load_baseline(country).query("target == @target")
        pair = mine.merge(ref[["date", "error"]], on="date", suffixes=("", "_ref"))
        e_ref, e_new = pair["error_ref"].to_numpy(), pair["error"].to_numpy()
        abs_stat, abs_p = diebold_mariano(e_ref, e_new, loss="absolute")
        stat, p = diebold_mariano(e_ref, e_new, loss="squared")
        rows.append({"country": country, "target": target, "model": model, "config": config,
                     "reference": "seasonal_naive", "n": len(pair),
                     "dm_abs_stat": abs_stat, "dm_abs_p": abs_p, "dm_stat": stat, "dm_p": p})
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
    """Write forecasts_, metrics_, tests_, rolling_ (and selection_) <model> to <CC>/results/; return the metrics."""
    out_dir = REPO_DIR / country / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    forecasts = forecasts[FORECAST_COLS].sort_values(["target", "model", "config", "date"])
    metrics = compute_metrics(forecasts)

    # Parquet for code, CSV for people and git diffs.
    forecasts.to_parquet(out_dir / f"forecasts_{model_name}.parquet", index=False)
    forecasts.round({"y_true": 4, "y_pred": 4, "error": 4}).to_csv(out_dir / f"forecasts_{model_name}.csv", index=False)

    # Every model except the baseline itself is tested against the baseline;
    # The DM results are also added to the metrics, next to the errors.
    if model_name != "baselines":
        tests = test_vs_baseline(forecasts)
        tests.round(4).to_csv(out_dir / f"tests_{model_name}.csv", index=False)
        metrics = metrics.merge(tests[["country", "target", "model", "config",
                                       "dm_abs_stat", "dm_abs_p", "dm_stat", "dm_p"]],
                                on=["country", "target", "model", "config"])
    metrics.round(4).to_csv(out_dir / f"metrics_{model_name}.csv", index=False)
    rolling_rmse(forecasts).round({"rolling_rmse": 4}).to_csv(out_dir / f"rolling_{model_name}.csv", index=False)
    # Models run with the A+X / B-X configs: Clark-West test of each feature.
    if forecasts["config"].str.startswith("A+").any():
        nested_tests(forecasts).round(4).to_csv(out_dir / f"selection_{model_name}.csv", index=False)
    return metrics
