from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------------------
# CONFIGURAZIONE PERCORSI E PARAMETRI
# ------------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent

IT_DIR = next(
    (
        p
        for p in [SCRIPT_DIR, *SCRIPT_DIR.parents]
        if (p / "interim" / "final_dataset" / "IT_final_dataset.csv").exists()
    ),
    None,
)
if IT_DIR is not None:
    INPUT_CSV = IT_DIR / "interim" / "final_dataset" / "IT_final_dataset.csv"
else:
    INPUT_CSV = Path.cwd() / "IT" / "interim" / "final_dataset" / "IT_final_dataset.csv"

OUTPUT_ROOT_DIR = SCRIPT_DIR / "granger_linear_results"

TARGETS = [
    "IT_bev_share_diff1",
    "IT_hev_share_diff1",
    "IT_phev_share_diff1",
]

INCENTIVE_COLS = [
    "IT_incentive_announced_bev",
    "IT_incentive_announced_hev",
    "IT_incentive_announced_phev",
    "IT_incentive_amount_bev",
    "IT_incentive_amount_hev",
    "IT_incentive_amount_phev",
]

MAX_TARGET_LAG = 3
FIXED_FEATURE_LAGS = 3
TRAIN_END_DATE = "2024-12-01"
ALPHA_SIGNIFICANCE = 0.05
HAC_MAXLAGS = 3  # Lag per stimatore Newey-West robusto a eteroschedasticita' e autocorrelazione


# ------------------------------------------------------------------------------
# COSTRUZIONE FEATURE CANDIDATE PER CIASCUN TARGET (3 LAG PER OGNI FEATURE)
# ------------------------------------------------------------------------------
def get_candidate_features_for_target(target_col: str) -> dict[str, list[str]]:
    candidates: dict[str, list[str]] = {
        "IT_cost_petrol_100km_diff1": [
            "IT_cost_petrol_100km_diff1_lag1",
            "IT_cost_petrol_100km_diff1_lag2",
            "IT_cost_petrol_100km_diff1_lag3",
        ],
        "IT_cost_diesel_100km_diff1": [
            "IT_cost_diesel_100km_diff1_lag1",
            "IT_cost_diesel_100km_diff1_lag2",
            "IT_cost_diesel_100km_diff1_lag3",
        ],
        "IT_cost_ev_100km_diff1": [
            "IT_cost_ev_100km_diff1_lag1",
            "IT_cost_ev_100km_diff1_lag2",
            "IT_cost_ev_100km_diff1_lag3",
        ],
        "IT_charging_points_per_100k_diff2": [
            "IT_charging_points_per_100k_diff2_lag1",
            "IT_charging_points_per_100k_diff2_lag2",
            "IT_charging_points_per_100k_diff2_lag3",
        ],
    }

    # Aggiunge i 3 lag per ciascuna variabile incentivi
    for inc_col in INCENTIVE_COLS:
        candidates[inc_col] = [f"{inc_col}_lag{l}" for l in range(1, FIXED_FEATURE_LAGS + 1)]

    # Aggiunge i 3 lag degli altri due target (effetti incrociati tra motorizzazioni)
    for other_target in TARGETS:
        if other_target != target_col:
            candidates[other_target] = [
                f"{other_target}_lag{l}" for l in range(1, FIXED_FEATURE_LAGS + 1)
            ]

    # Stagionalita' deterministica mensile (nota a priori senza leakage)
    candidates["seasonality_month"] = ["month_sin", "month_cos"]

    return candidates


# ------------------------------------------------------------------------------
# STIMA ARDL OLS CON COVARIANZA ROBUSTA NEWEY-WEST (HAC)
# ------------------------------------------------------------------------------
def fit_ols_hac(y: pd.Series, X_cols: list[str], df_train: pd.DataFrame):
    X = sm.add_constant(df_train[X_cols].astype(float), has_constant="add")
    model = sm.OLS(y.astype(float), X)
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": HAC_MAXLAGS})
    return res


# ------------------------------------------------------------------------------
# ESECUZIONE GRANGER LINEARE + TEST DI WALD PER UN SINGOLO TARGET
# ------------------------------------------------------------------------------
def run_granger_for_target(df_train: pd.DataFrame, target_col: str) -> pd.DataFrame:
    target_out_dir = OUTPUT_ROOT_DIR / target_col
    coef_out_dir = target_out_dir / "feature_models"
    target_out_dir.mkdir(parents=True, exist_ok=True)
    coef_out_dir.mkdir(parents=True, exist_ok=True)

    y = df_train[target_col].astype(float)

    # 1. SELEZIONE MODELLO AUTOREGRESSIVO BASELINE OTTIMALE (p = 1..3) TRAMITE BIC
    baseline_rows = []
    baseline_models = {}

    for p in range(1, MAX_TARGET_LAG + 1):
        ar_cols = [f"{target_col}_lag{l}" for l in range(1, p + 1)]
        res_ar = fit_ols_hac(y, ar_cols, df_train)
        baseline_models[p] = res_ar

        lb_test = acorr_ljungbox(res_ar.resid, lags=[min(6, len(df_train) // 5)], return_df=True)
        lb_pvalue = float(lb_test["lb_pvalue"].iloc[0])

        baseline_rows.append(
            {
                "target": target_col,
                "ar_order_p": p,
                "target_lags_included": ";".join(ar_cols),
                "n_obs": int(res_ar.nobs),
                "n_params": int(len(ar_cols) + 1),
                "bic": float(res_ar.bic),
                "aic": float(res_ar.aic),
                "log_likelihood": float(res_ar.llf),
                "r_squared": float(res_ar.rsquared),
                "adj_r_squared": float(res_ar.rsquared_adj),
                "ljung_box_pvalue": lb_pvalue,
                "is_winner": False,
            }
        )

    df_baseline = pd.DataFrame(baseline_rows)
    winner_idx = int(df_baseline["bic"].idxmin())
    df_baseline.loc[winner_idx, "is_winner"] = True
    winner_p = int(df_baseline.loc[winner_idx, "ar_order_p"])
    winner_bic = float(df_baseline.loc[winner_idx, "bic"])

    df_baseline.to_csv(target_out_dir / "baseline_bic_selection.csv", index=False)

    print(f"\n{'=' * 78}")
    print(f"TARGET: {target_col} | Training obs: {len(df_train)} | Baseline vincitore: AR({winner_p}) (BIC={winner_bic:.4f})")
    print(f"{'=' * 78}")

    # 2. STIMA REGRESSORE BASELINE(p*) + 3 LAG DI CIASCUNA FEATURE X + TEST F DI WALD
    winner_ar_cols = [f"{target_col}_lag{l}" for l in range(1, winner_p + 1)]
    candidate_features = get_candidate_features_for_target(target_col)

    wald_rows = []
    for feat_name, feat_lag_cols in candidate_features.items():
        missing_cols = [c for c in feat_lag_cols if c not in df_train.columns]
        if missing_cols:
            raise ValueError(f"Colonne mancanti nel dataset per '{feat_name}': {missing_cols}")

        full_cols = winner_ar_cols + feat_lag_cols
        res_full = fit_ols_hac(y, full_cols, df_train)

        # Salva CSV dei coefficienti del modello con questa feature
        conf_int = res_full.conf_int(alpha=0.05)
        df_coef = pd.DataFrame(
            {
                "term": res_full.params.index,
                "role": [
                    "intercept"
                    if term == "const"
                    else ("target_lag" if term in winner_ar_cols else "candidate_feature_lag")
                    for term in res_full.params.index
                ],
                "coef": res_full.params.values,
                "std_err_hac": res_full.bse.values,
                "t_stat": res_full.tvalues.values,
                "p_value": res_full.pvalues.values,
                "ci_lower_95": conf_int[0].values,
                "ci_upper_95": conf_int[1].values,
            }
        )
        df_coef.to_csv(coef_out_dir / f"coefficients_{feat_name}.csv", index=False)

        # Test di Wald congiunto: H0: beta_1 = beta_2 = ... = beta_q = 0
        hypothesis = " = ".join(feat_lag_cols) + " = 0"
        wald_res = res_full.wald_test(hypothesis, scalar=True)
        f_stat = float(np.squeeze(wald_res.statistic))
        p_val_wald = float(np.squeeze(wald_res.pvalue))

        # Calcola anche Wald chi2 asintotico per completezza
        wald_chi2_res = res_full.wald_test(hypothesis, use_f=False, scalar=True)
        chi2_stat = float(np.squeeze(wald_chi2_res.statistic))
        p_val_chi2 = float(np.squeeze(wald_chi2_res.pvalue))

        passed_linear = p_val_wald < ALPHA_SIGNIFICANCE
        bic_diff = float(res_full.bic - winner_bic)

        wald_rows.append(
            {
                "target": target_col,
                "baseline_ar_order": winner_p,
                "feature": feat_name,
                "tested_columns": ";".join(feat_lag_cols),
                "n_tested_params": len(feat_lag_cols),
                "wald_f_stat": f_stat,
                "wald_f_pvalue": p_val_wald,
                "wald_chi2_stat": chi2_stat,
                "wald_chi2_pvalue": p_val_chi2,
                "baseline_bic": winner_bic,
                "model_with_x_bic": float(res_full.bic),
                "bic_diff_vs_baseline": bic_diff,
                "r_squared_with_x": float(res_full.rsquared),
                "granger_linear_significant_005": passed_linear,
                "esito_test_lineare": (
                    "GRANGER_CAUSA_LINEARE (p < 0.05)"
                    if passed_linear
                    else "NON_SIGNIFICATIVA_LINEARE (verifica con test non lineare)"
                ),
            }
        )

        status_str = "PASSA (p < 0.05)" if passed_linear else "non sig."
        print(
            f"  - {feat_name:35s} | F={f_stat:7.4f} | p_Wald={p_val_wald:.4f} [{status_str}] | "
            f"delta_BIC={bic_diff:+.2f}"
        )

    df_wald = pd.DataFrame(wald_rows).sort_values("wald_f_pvalue").reset_index(drop=True)
    df_wald.to_csv(target_out_dir / "wald_test_results.csv", index=False)

    return df_wald


# ------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------
def main() -> None:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Dataset finale non trovato in: {INPUT_CSV}")

    OUTPUT_ROOT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # 1. Produce sul momento i lag fino a 3 mesi indietro per target e incentivi
    cols_to_lag = TARGETS + INCENTIVE_COLS
    for col in cols_to_lag:
        if col not in df.columns:
            raise ValueError(f"Colonna '{col}' non trovata nel dataset.")
        for lag in range(1, MAX_TARGET_LAG + 1):
            df[f"{col}_lag{lag}"] = df[col].shift(lag)

    # Allinea tutte le righe valide (elimina i primi 3 mesi con NaN dovuti ai lag)
    df_clean = df.dropna().reset_index(drop=True)

    # Filtra esclusivamente il training set (giugno 2019 -> fine 2024)
    df_train = df_clean[df_clean["date"] <= pd.to_datetime(TRAIN_END_DATE)].reset_index(drop=True)

    print(f"Dataset caricato: {INPUT_CSV}")
    print(
        f"Training set allineato: {df_train['date'].min().strftime('%Y-%m-%d')} -> "
        f"{df_train['date'].max().strftime('%Y-%m-%d')} ({len(df_train)} mesi)"
    )
    print(f"Cartella output: {OUTPUT_ROOT_DIR}")

    all_wald_dfs = []
    for target_col in TARGETS:
        df_wald_target = run_granger_for_target(df_train, target_col)
        all_wald_dfs.append(df_wald_target)

    df_all_summary = pd.concat(all_wald_dfs, ignore_index=True)
    df_all_summary.to_csv(OUTPUT_ROOT_DIR / "wald_test_summary_all_targets.csv", index=False)

    print(f"\nElaborazione completata. Tutti i risultati sono stati salvati in: {OUTPUT_ROOT_DIR}")


if __name__ == "__main__":
    main()