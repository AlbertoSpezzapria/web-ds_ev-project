"""Pre-training tests: which features (and which lags) are related to each target.

Shared by all countries. Usage (from the repository root), after the country's
model dataset script (DE: DE/src/07_build_model_dataset.py):
    .venv/bin/python common/src/feature_pretests.py --country DE

INPUT
    <CC>/processed/<prefix>_stationary_series.parquet: one column per feature,
    already stationary (levels or differences), BEFORE the lags. The tests
    themselves look for the useful lags.

ALL THE MONTHS (up to --train-end, by default the last month) are used:
decided with the partner, there is no hold-out period.

TESTS (targets = bev/phev/hev share; features = the continuous series)
1. Cross-correlation after PRE-WHITENING (Box-Jenkins)
   Many economic series are correlated with their own past: without filtering,
   that inner dynamic makes the cross-correlation look significant at many lags.
   For each feature x:
     a. fit an autoregressive model AR(p) to x, p chosen by AIC (p <= 6);
     b. filter x AND the target y with the same AR coefficients;
     c. correlate the filtered y at month t with the filtered x at month t-k,
        for k = 1..MAX_LAG (x leads y by k months).
   A correlation counts when it is outside +-1.96/sqrt(n) (p < 0.05).
2. Granger causality
   Does the past of x (lags 1..p) improve the prediction of y beyond the past
   of y itself? F-test for each number of lags p = 1..GRANGER_LAG.
3. Collinearity between the features
   Correlation matrix and VIF (variance inflation factor). Near-duplicates
   (|r| > 0.8 or VIF > 10) should be kept as one feature or tested as a group.

4. Noise of each series (targets and continuous features)
   Classic standard deviation (sigma) against two robust ones that ignore the
   few extreme months: sigma_mad = 1.4826 x median |x - median(x)| and
   sigma_iqr = IQR / 1.349 (both equal sigma for normal data).
   sigma / sigma_mad ~ 1: steady noise; >> 1 (> 1.5): the variance comes from a
   few spikes (e.g. an incentive change), reported with the month of the
   largest robust deviation. Excess kurtosis > 0: fatter tails than normal.
   Ljung-Box (lags 6 and 12): is the series white noise (p >= 0.05), i.e.
   without autocorrelation a model could use?

MULTIPLE TESTING
   Many tests are run at once (targets x features x lags): at the 5% level some
   come out significant by chance. All p-values of a test family are corrected
   with Benjamini-Hochberg (false discovery rate); "significant" uses the
   corrected p-value.

NOT TESTED HERE: the incentive features (amounts and announced dummies per car
type). They change only a few times, so a correlation would rest on a handful
of events. They are judged in the models (add/remove one feature, Clark-West).

With about 89 months these tests have low power: use them to choose
CANDIDATES, not as final proof.

OUTPUTS (<CC>/processed/pretests/)
    <prefix>_ccf.csv                 target, feature, lag, corr, band, p, p_adj, significant
    <prefix>_granger.csv             target, feature, lags, F, p, p_adj, significant
    <prefix>_feature_correlation.csv correlation matrix of the features
    <prefix>_vif.csv                 VIF of each feature
    <prefix>_noise.csv               one row per series: n, std, sigma_mad, sigma_iqr,
                                     std_mad, kurtosis, peak_date, peak_z,
                                     ljungbox_p6, ljungbox_p12
    <prefix>_pretests_summary.csv    one row per target x feature: significant
                                     lags, strongest lag, best Granger result,
                                     and whether it is a candidate
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
from statsmodels.tsa.ar_model import ar_select_order
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import grangercausalitytests

# ------------------------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------------------------
TRAIN_END = "2026-10-01"  # last month used: every month (no hold-out period)
MAX_LAG = 12              # cross-correlation lags, in months
GRANGER_LAG = 6           # Granger tests with 1..GRANGER_LAG lags
MAX_AR = 6                # highest AR order tried for pre-whitening
ALPHA = 0.05              # significance level, after correction

TARGETS = ["bev_share", "phev_share", "hev_share"]

REPO_DIR = Path(__file__).resolve().parent.parent.parent  # repository root
FILE_PREFIX = {"DE": "germany", "IT": "italy", "FR": "france", "ES": "spain"}


# ------------------------------------------------------------------------------
# READING
# ------------------------------------------------------------------------------
def load_series(path: Path, train_end: str) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Training months of the stationary series, and the target / feature columns."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run the country's model dataset script first")
    df = pd.read_parquet(path).sort_values("date").set_index("date")
    df = df[df.index <= pd.Timestamp(train_end)]

    # Target columns keep their transformation in the name (bev_share_diff2, ...).
    targets = [c for c in df.columns if any(c.startswith(t + "_") for t in TARGETS)]
    # Continuous features only: the incentive features (amounts that change a
    # few times, 0/1 dummies) are left to the models.
    is_dummy = lambda c: (c.startswith("incentive_") or c.endswith("_dummy")
                          or set(df[c].dropna().unique()) <= {0, 1})
    features = [c for c in df.columns if c not in targets and not is_dummy(c)]
    return df, targets, features


# ------------------------------------------------------------------------------
# TEST 1: CROSS-CORRELATION AFTER PRE-WHITENING
# ------------------------------------------------------------------------------
def ar_filter(series: pd.Series, coefs: np.ndarray) -> pd.Series:
    """series(t) - sum_i coefs[i] * series(t - i - 1): removes the AR dynamic."""
    out = series.copy()
    for i, phi in enumerate(coefs, start=1):
        out = out - phi * series.shift(i)
    return out


def prewhiten_coefs(x: pd.Series) -> np.ndarray:
    """AR coefficients of x, with the order chosen by AIC (empty if AR(0))."""
    sel = ar_select_order(x.dropna().to_numpy(), maxlag=MAX_AR, ic="aic", trend="c")
    if not sel.ar_lags:
        return np.array([])
    fit = sel.model.fit()
    # params = [constant, phi_1, ..., phi_p]; the constant does not change a correlation.
    coefs = np.zeros(max(sel.ar_lags))
    for lag, phi in zip(sel.ar_lags, fit.params[1:]):
        coefs[lag - 1] = phi
    return coefs


def cross_correlation(df: pd.DataFrame, targets: list[str], features: list[str]) -> pd.DataFrame:
    """Correlation between target(t) and feature(t - k) after pre-whitening, k = 1..MAX_LAG."""
    rows = []
    for x_col in features:
        coefs = prewhiten_coefs(df[x_col])
        x_f = ar_filter(df[x_col], coefs)
        for y_col in targets:
            # Same filter on the target, so only the link between the two is left.
            y_f = ar_filter(df[y_col], coefs)
            for k in range(1, MAX_LAG + 1):
                pair = pd.concat([y_f, x_f.shift(k)], axis=1).dropna()
                n = len(pair)
                r = pair.iloc[:, 0].corr(pair.iloc[:, 1])
                rows.append({
                    "target": y_col, "feature": x_col, "lag": k, "ar_order": len(coefs),
                    "n": n, "corr": r, "band": 1.96 / np.sqrt(n),
                    # Under no correlation, r * sqrt(n) is about standard normal.
                    "p": 2 * (1 - norm.cdf(abs(r) * np.sqrt(n))),
                })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------
# TEST 2: GRANGER CAUSALITY
# ------------------------------------------------------------------------------
def granger(df: pd.DataFrame, targets: list[str], features: list[str]) -> pd.DataFrame:
    """F-test: do lags 1..p of the feature improve an AR(p) model of the target?"""
    rows = []
    for y_col in targets:
        for x_col in features:
            # grangercausalitytests checks whether the 2nd column helps predict the 1st.
            pair = df[[y_col, x_col]].dropna()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # statsmodels deprecation notices
                res = grangercausalitytests(pair, maxlag=GRANGER_LAG)
            for p, out in res.items():
                f_stat, p_value = out[0]["ssr_ftest"][:2]
                rows.append({"target": y_col, "feature": x_col, "lags": p,
                             "n": len(pair), "F": f_stat, "p": p_value})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------
# TEST 3: COLLINEARITY
# ------------------------------------------------------------------------------
def collinearity(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Correlation matrix and VIF of the features (same month)."""
    x = df[features].dropna()
    corr = x.corr().round(3)
    exog = add_constant(x)
    vif = pd.DataFrame({
        "feature": features,
        # Column 0 is the constant, so feature i is column i + 1.
        "vif": [variance_inflation_factor(exog.to_numpy(), i + 1) for i in range(len(features))],
    })
    return corr, vif


# ------------------------------------------------------------------------------
# SUMMARY
# ------------------------------------------------------------------------------
def adjust(table: pd.DataFrame) -> pd.DataFrame:
    """Benjamini-Hochberg correction over the whole table, and the significance flag."""
    table["p_adj"] = multipletests(table["p"], method="fdr_bh")[1]
    table["significant"] = table["p_adj"] < ALPHA
    return table


def summarise(ccf: pd.DataFrame, gr: pd.DataFrame) -> pd.DataFrame:
    """One row per target x feature with what the two tests say."""
    rows = []
    for (y_col, x_col), c in ccf.groupby(["target", "feature"], sort=False):
        g = gr[(gr["target"] == y_col) & (gr["feature"] == x_col)]
        strongest = c.loc[c["corr"].abs().idxmax()]
        best_g = g.loc[g["p_adj"].idxmin()]
        sig_lags = c.loc[c["significant"], "lag"].tolist()
        rows.append({
            "target": y_col, "feature": x_col,
            "ccf_significant_lags": " ".join(map(str, sig_lags)),
            "ccf_strongest_lag": int(strongest["lag"]),
            "ccf_strongest_corr": round(strongest["corr"], 3),
            "granger_best_lags": int(best_g["lags"]),
            "granger_best_p_adj": round(best_g["p_adj"], 4),
            # Candidate = at least one of the two tests is significant after correction.
            "candidate": bool(sig_lags) or bool(best_g["significant"]),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# TEST 4: NOISE (CLASSIC VS ROBUST VARIANCE) AND WHITE NOISE
# ------------------------------------------------------------------------------
def noise(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Classic and robust spread of each series, its most extreme month, and Ljung-Box."""
    rows = []
    for col in columns:
        x = df[col].dropna()
        med = x.median()
        sigma_mad = 1.4826 * (x - med).abs().median()
        sigma_iqr = (x.quantile(0.75) - x.quantile(0.25)) / 1.349
        z = (x - med) / sigma_mad if sigma_mad > 0 else pd.Series(np.nan, index=x.index)
        lb = acorr_ljungbox(x, lags=[6, 12])
        rows.append({
            "series": col, "n": len(x), "std": x.std(ddof=1),
            "sigma_mad": sigma_mad, "sigma_iqr": sigma_iqr,
            "std_mad": x.std(ddof=1) / sigma_mad if sigma_mad > 0 else np.nan,
            "kurtosis": x.kurt(),
            "peak_date": z.abs().idxmax().strftime("%Y-%m") if z.notna().any() else None,
            "peak_z": z.loc[z.abs().idxmax()] if z.notna().any() else np.nan,
            "ljungbox_p6": lb["lb_pvalue"].iloc[0], "ljungbox_p12": lb["lb_pvalue"].iloc[1],
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-correlation, Granger and collinearity tests.")
    parser.add_argument("--country", required=True, choices=sorted(FILE_PREFIX), help="country code, e.g. DE")
    parser.add_argument("--train-end", default=TRAIN_END, help=f"last training month (default {TRAIN_END})")
    args = parser.parse_args()

    prefix = FILE_PREFIX[args.country]
    processed = REPO_DIR / args.country / "processed"
    out_dir = processed / "pretests"
    out_dir.mkdir(parents=True, exist_ok=True)

    df, targets, features = load_series(processed / f"{prefix}_stationary_series.parquet", args.train_end)
    print(f"Training months: {df.index.min():%Y-%m} to {df.index.max():%Y-%m}")
    print(f"Targets: {targets}\nFeatures: {features}\n")

    ccf = adjust(cross_correlation(df, targets, features))
    gr = adjust(granger(df, targets, features))
    corr, vif = collinearity(df, features)
    summary = summarise(ccf, gr)
    noise_table = noise(df, targets + features)

    ccf.round(4).to_csv(out_dir / f"{prefix}_ccf.csv", index=False)
    gr.round(4).to_csv(out_dir / f"{prefix}_granger.csv", index=False)
    corr.to_csv(out_dir / f"{prefix}_feature_correlation.csv")
    vif.round(2).to_csv(out_dir / f"{prefix}_vif.csv", index=False)
    summary.to_csv(out_dir / f"{prefix}_pretests_summary.csv", index=False)
    noise_table.round(4).to_csv(out_dir / f"{prefix}_noise.csv", index=False)

    print("Summary (p-values corrected with Benjamini-Hochberg):")
    print(summary.to_string(index=False))
    print("\nCollinearity between features (same month):")
    print(corr.to_string())
    print(vif.round(2).to_string(index=False))
    print("\nNoise (classic vs robust standard deviation, Ljung-Box):")
    print(noise_table.round(3).to_string(index=False))
