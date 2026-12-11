"""Model-ready dataset for Germany: only the features used for training, made
stationary and lagged.

Run after 06_build_dataset.py (from the repository root):
    .venv/bin/python DE/src/07_build_model_dataset.py

Input:  DE/processed/germany_dataset.parquet (all the features, in levels)
Output: DE/processed/germany_model_dataset.(parquet|csv)
        DE/processed/germany_stationarity_report.csv
        DE/processed/germany_stationary_series.(parquet|csv): the stationary
            series before the lags (one column per feature, same month),
            input of common/src/feature_pretests.py

Steps
1. FEATURE SELECTION (decided with the project partner)
   Targets:         bev_share, phev_share, hev_share
   Running costs:   cost per 100 km of a petrol car, a diesel car and an
                    electric car (cost_petrol/diesel/ev_100km)
   Infrastructure:  charging_points_per_100k
   Incentives:      four 0/1 dummies: one per car type, 1 when a public grant
                    for that type is in force (amount > 0), and
                    incentive_announced_dummy
   Seasonality:     month_sin, month_cos

2. STATIONARITY (same rule as the Italian pipeline)
   A series is stationary when the ADF test rejects a unit root (p < ALPHA)
   AND the KPSS test does not reject stationarity (p >= ALPHA). If it is not,
   it is differenced (value - value of the previous month) and tested again,
   up to MAX_DIFF times. The tests use only the months up to TRAIN_END, so the
   choice of the transformation does not look at the test period.
   EXCEPTION FOR THE TARGETS: they are differenced at most once
   (MAX_DIFF_TARGETS). The tests asked for a 2nd difference of bev_share,
   because the break of January 2024 (end of the Umweltbonus) looks like a
   unit root to them. But a 2nd difference over-differences the share
   (autocorrelation at lag 1 of -0.63) and makes the models extrapolate the
   last jump: after the incentive shocks the forecasts missed by 26 points.
   With the 1st difference, "no change predicted" means "same share as last
   month", a sound starting point. The report keeps the test results and
   marks the capped series.
   Not tested, kept as 0/1: the incentive dummies. Not tested either:
   month_sin/cos (deterministic).
   Output names: <col>_level (d = 0), <col>_diff1, <col>_diff2.

3. LAGS
   Every continuous feature gets the lags 1, 2 and 3 months (<name>_lag1..3).
   The targets are also kept at lag 0 (same month): that is the value to
   predict (y), never an input. month_sin/cos are kept at lag 0 only: the
   calendar is known in advance.
   The incentive dummies are kept at lag 0 only, with no lags: whether a
   grant is in force (or announced) in the forecast month is known when the
   forecast is made, like the calendar, and the lags of a 0/1 step add only
   copies of the same few events.
   The first rows, where a difference or a lag is missing, are dropped.
"""
import warnings
from pathlib import Path

import pandas as pd
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss

# ------------------------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------------------------
ALPHA = 0.05              # significance level of both tests
MAX_DIFF = 2              # never difference more than twice
MAX_DIFF_TARGETS = 1      # targets: at most once (see step 2 of the docstring)
TRAIN_END = "2025-10-01"  # last month used to choose the transformation
                          # (hold-out test: 2025-11 to 2026-10, see common/SCHEMA.md)
LAGS = [1, 2, 3]          # months

TARGETS = ["bev_share", "phev_share", "hev_share"]
# Continuous features: tested for stationarity.
TESTED = TARGETS + [
    "cost_petrol_100km", "cost_diesel_100km", "cost_ev_100km",
    "charging_points_per_100k",
]
# Incentive dummies: 1 when a public grant for that car type is in force.
# They are built from these amount columns (see load_features).
INCENTIVE_DUMMIES = {
    "incentive_bev_dummy": "incentive_amount_bev_eur",
    "incentive_phev_dummy": "incentive_amount_phev_eur",
    "incentive_hev_dummy": "incentive_amount_hev_eur",
}
# 0/1 events: kept as they are, not tested.
UNTESTED = list(INCENTIVE_DUMMIES) + ["incentive_announced_dummy"]
CALENDAR = ["month_sin", "month_cos"]

# ------------------------------------------------------------------------------
# PATHS
# ------------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent  # .../DE
PROCESSED_DIR = BASE_DIR / "processed"
INPUT_FILE = PROCESSED_DIR / "germany_dataset.parquet"


def load_features() -> pd.DataFrame:
    """Read the full dataset and keep (or compute) only the selected features, in levels."""
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"{INPUT_FILE} not found: run 06_build_dataset.py first")
    df = pd.read_parquet(INPUT_FILE).sort_values("date").reset_index(drop=True)

    # Incentive dummies: only whether a grant exists, not how big it is.
    for dummy, amount in INCENTIVE_DUMMIES.items():
        df[dummy] = (df[amount] > 0).astype("int64")

    return df[["date"] + TESTED + UNTESTED + CALENDAR]


def stationarity_tests(series: pd.Series) -> tuple[float, float, bool]:
    """p-values of ADF and KPSS, and whether the series counts as stationary."""
    clean = series.dropna().astype(float)
    adf_p = adfuller(clean, autolag="AIC", result_object=False)[1]
    # KPSS only reports p-values between 0.01 and 0.10 and warns outside that
    # range: the warning is expected and does not change the decision.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        kpss_p = kpss(clean, regression="c", nlags="auto", result_object=False)[1]
    return adf_p, kpss_p, (adf_p < ALPHA) and (kpss_p >= ALPHA)


def make_stationary(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Difference each tested feature until it passes both tests; return data and report."""
    train = df["date"] <= pd.Timestamp(TRAIN_END)
    out = df[["date"]].copy()
    report = []

    for col in TESTED:
        series = df[col].astype(float)
        adf_0, kpss_0, ok = stationarity_tests(series[train])
        adf_p, kpss_p, d = adf_0, kpss_0, 0
        max_d = MAX_DIFF_TARGETS if col in TARGETS else MAX_DIFF
        # Difference once more while the series fails the tests.
        while not ok and d < max_d:
            series = series.diff()
            d += 1
            adf_p, kpss_p, ok = stationarity_tests(series[train])

        name = f"{col}_level" if d == 0 else f"{col}_diff{d}"
        out[name] = series.round(6)
        report.append({
            "feature": col, "output_column": name, "diff_order": d,
            "adf_p_levels": round(adf_0, 4), "kpss_p_levels": round(kpss_0, 4),
            "adf_p_final": round(adf_p, 4), "kpss_p_final": round(kpss_p, 4),
            # False = still not stationary after MAX_DIFF differences
            # (usually a structural break): to be checked by hand.
            "stationary": ok,
            # The tests would difference again, but the cap stops them.
            "capped": (not ok) and d == max_d and max_d < MAX_DIFF,
        })

    for col in UNTESTED:
        out[col] = df[col]
        report.append({"feature": col, "output_column": col, "diff_order": 0,
                       "stationary": "not tested (0/1 dummy)"})

    report = pd.DataFrame(report)
    report.insert(0, "train_end", TRAIN_END)
    return out, report


def add_lags(stat: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Targets at lag 0 (y) + lags 1..3 of every continuous feature + dummies at lag 0 + month_sin/cos."""
    features = [c for c in stat.columns if c not in ["date"] + UNTESTED]
    target_cols = [c for c in features if any(c.startswith(t + "_") for t in TARGETS)]

    blocks = {"date": stat["date"]}
    blocks.update({col: stat[col] for col in target_cols})  # y, lag 0
    blocks.update({f"{col}_lag{k}": stat[col].shift(k) for col in features for k in LAGS})
    blocks.update({col: stat[col] for col in UNTESTED})      # dummies, lag 0 only
    out = pd.DataFrame(blocks)
    out = out.merge(calendar, on="date")

    # Drop the first rows, where a difference or a lag is not available.
    return out.dropna().reset_index(drop=True)


if __name__ == "__main__":
    levels = load_features()
    stationary, report = make_stationary(levels)
    model_df = add_lags(stationary, levels[["date"] + CALENDAR])

    # Parquet for code, CSV for people and git diffs.
    model_df.to_parquet(PROCESSED_DIR / "germany_model_dataset.parquet", index=False)
    model_df.to_csv(PROCESSED_DIR / "germany_model_dataset.csv", index=False)
    report.to_csv(PROCESSED_DIR / "germany_stationarity_report.csv", index=False)
    # The same series before the lags: the cross-correlation tests look for
    # the useful lags themselves. The first rows (NaN from differencing) are kept.
    stationary.to_parquet(PROCESSED_DIR / "germany_stationary_series.parquet", index=False)
    stationary.to_csv(PROCESSED_DIR / "germany_stationary_series.csv", index=False)

    print(report.drop(columns="train_end").to_string(index=False))
    print(f"\n{len(model_df)} months ({model_df['date'].min():%Y-%m} to {model_df['date'].max():%Y-%m}), "
          f"{model_df.shape[1]} columns")
    print(list(model_df.columns))
