"""Complete <CC>/processed/ for a country whose pipeline stops at the model dataset (Italy).

The shared scripts need three files that the Italian pipeline (IT/src/07-09)
does not write to IT/processed/. This script derives them from the pipeline's
own outputs, without changing any of them. Usage (from the repository root),
after IT/src/09_lag.py:
    .venv/bin/python common/src/complete_processed.py --country IT

INPUT (<CC>/interim/)
    <prefix>_features_aggregated.parquet   the model features in levels
    <prefix>_features_stationary.parquet   the same features, made stationary

OUTPUT (<CC>/processed/), the same files and columns as Germany (DE/src/07):
    <prefix>_features_levels.(parquet|csv)   input of the Mistral prompts
    <prefix>_stationary_series.(parquet|csv) input of common/src/feature_pretests.py
    <prefix>_stationarity_report.csv         ADF and KPSS on all the months:
        diff_order  order chosen by the country's pipeline
        rule_order  order the shared rule gives (ADF rejects AND KPSS does not,
                    at most MAX_DIFF differences, targets at most once)
        same_rule   True when the two agree: then the two countries' model
                    datasets follow the same procedure
"""
import argparse
import re
import warnings
from pathlib import Path

import pandas as pd
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss

ALPHA = 0.05
MAX_DIFF = 2
MAX_DIFF_TARGETS = 1
TARGETS = ["bev_share", "phev_share", "hev_share"]
CAR_TYPES = ["bev", "phev", "hev"]
INCENTIVES = ([f"incentive_amount_{t}" for t in CAR_TYPES]
              + [f"incentive_announced_{t}" for t in CAR_TYPES])

REPO_DIR = Path(__file__).resolve().parent.parent.parent  # repository root
FILE_PREFIX = {"DE": "germany", "IT": "italy"}


def stationarity_tests(series: pd.Series) -> tuple[float, float, bool]:
    """p-values of ADF and KPSS, and whether the series counts as stationary (same test as DE/src/07)."""
    clean = series.dropna().astype(float)
    adf_p = adfuller(clean, autolag="AIC", result_object=False)[1]
    with warnings.catch_warnings():  # KPSS warns when p is outside 0.01-0.10
        warnings.simplefilter("ignore", InterpolationWarning)
        kpss_p = kpss(clean, regression="c", nlags="auto", result_object=False)[1]
    return adf_p, kpss_p, (adf_p < ALPHA) and (kpss_p >= ALPHA)


def report_row(base: str, levels: pd.Series, chosen: str) -> dict:
    """Test results of one series: on the levels, on the chosen transformation, and the shared rule."""
    match = re.search(r"_diff(\d)$", chosen)
    order = int(match.group(1)) if match else 0
    adf_0, kpss_0, ok = stationarity_tests(levels)

    # The shared rule: difference while the tests fail, up to the cap.
    cap = MAX_DIFF_TARGETS if base in TARGETS else MAX_DIFF
    series, rule_order = levels.astype(float), 0
    while not ok and rule_order < cap:
        series = series.diff()
        rule_order += 1
        _, _, ok = stationarity_tests(series)

    transformed = levels.astype(float)
    for _ in range(order):
        transformed = transformed.diff()
    adf_p, kpss_p, stationary = stationarity_tests(transformed)
    return {"feature": base, "output_column": chosen, "diff_order": order,
            "adf_p_levels": round(adf_0, 4), "kpss_p_levels": round(kpss_0, 4),
            "adf_p_final": round(adf_p, 4), "kpss_p_final": round(kpss_p, 4),
            "stationary": stationary, "rule_order": rule_order, "same_rule": order == rule_order}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write the processed files the shared scripts need.")
    parser.add_argument("--country", required=True, choices=sorted(FILE_PREFIX), help="country code, e.g. IT")
    parser.add_argument("--root", default=str(REPO_DIR), help="repository root (default: this repository)")
    args = parser.parse_args()

    prefix = FILE_PREFIX[args.country]
    interim = Path(args.root) / args.country / "interim"
    processed = Path(args.root) / args.country / "processed"
    processed.mkdir(parents=True, exist_ok=True)

    levels = pd.read_parquet(interim / f"{prefix}_features_aggregated.parquet")
    stationary = pd.read_parquet(interim / f"{prefix}_features_stationary.parquet")
    for df in (levels, stationary):
        df["date"] = pd.to_datetime(df["date"])

    # Same column order as Germany: date, targets, costs, charging points, incentives.
    level_cols = ["date"] + [c for c in levels.columns if c != "date" and c not in INCENTIVES] + INCENTIVES
    levels = levels[level_cols]
    stat_cols = ["date"] + [c for c in stationary.columns if c != "date" and c not in INCENTIVES] + INCENTIVES
    stationary = stationary[stat_cols]

    rows = []
    for col in stationary.columns:
        if col == "date":
            continue
        if col in INCENTIVES:
            rows.append({"feature": col, "output_column": col, "diff_order": 0,
                         "stationary": "not tested (incentive)"})
            continue
        base = re.sub(r"_(level|diff\d)$", "", col)
        rows.append(report_row(base, levels[base], col))
    report = pd.DataFrame(rows)
    report.insert(0, "last_month", f"{levels['date'].max():%Y-%m-%d}")
    report["rule_order"] = report["rule_order"].astype("Int64")

    levels.to_parquet(processed / f"{prefix}_features_levels.parquet", index=False)
    levels.to_csv(processed / f"{prefix}_features_levels.csv", index=False)
    stationary.to_parquet(processed / f"{prefix}_stationary_series.parquet", index=False)
    stationary.to_csv(processed / f"{prefix}_stationary_series.csv", index=False)
    report.to_csv(processed / f"{prefix}_stationarity_report.csv", index=False)

    print(report.drop(columns="last_month").to_string(index=False))
    print(f"\nWritten to {processed}")
