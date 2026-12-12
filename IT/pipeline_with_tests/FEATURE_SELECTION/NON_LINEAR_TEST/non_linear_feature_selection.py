from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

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

OUTPUT_ROOT_DIR = SCRIPT_DIR / "granger_nonlinear_results"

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

MAX_LAG = 3
TRAIN_END_DATE = "2024-12-01"
N_SPLITS_CV = 5
N_PERMUTATIONS = 500
BLOCK_SIZE = 4  # Dimensione blocco (mesi) per preservare l'autocorrelazione interna di X
ALPHA_SIGNIFICANCE = 0.05
RANDOM_SEED = 42

# Iperparametri conservativi per campioni mensili piccoli (~67 righe)
# n_jobs=1 evita l'overhead dei processi paralleli di joblib su 67 righe (15x piu' veloce)
EXTRATREES_PARAMS = {
    "n_estimators": 150,
    "max_depth": 3,
    "min_samples_leaf": 4,
    "max_features": "sqrt",
    "random_state": RANDOM_SEED,
    "n_jobs": 1,
}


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

    for inc_col in INCENTIVE_COLS:
        candidates[inc_col] = [f"{inc_col}_lag{l}" for l in range(1, MAX_LAG + 1)]

    for other_target in TARGETS:
        if other_target != target_col:
            candidates[other_target] = [
                f"{other_target}_lag{l}" for l in range(1, MAX_LAG + 1)
            ]

    candidates["seasonality_month"] = ["month_sin", "month_cos"]

    return candidates


# ------------------------------------------------------------------------------
# VALUTAZIONE RMSE MEDIO SU VALIDAZIONE TEMPORALE INTERNA (TimeSeriesSplit)
# ------------------------------------------------------------------------------
def evaluate_tscv_rmse(
    X: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> float:
    fold_rmses = []
    for train_idx, val_idx in splits:
        model = ExtraTreesRegressor(**EXTRATREES_PARAMS)
        model.fit(X[train_idx], y[train_idx])
        preds = model.predict(X[val_idx])
        fold_rmses.append(float(root_mean_squared_error(y[val_idx], preds)))
    return float(np.mean(fold_rmses))


# ------------------------------------------------------------------------------
# PERMUTAZIONE A BLOCCHI CONGIUNTA DEI LAG DI X
# ------------------------------------------------------------------------------
def block_permute_matrix(
    X_block: np.ndarray,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n_samples = X_block.shape[0]
    blocks = [X_block[i : i + block_size] for i in range(0, n_samples, block_size)]
    perm_order = rng.permutation(len(blocks))
    return np.vstack([blocks[idx] for idx in perm_order])


# ------------------------------------------------------------------------------
# ESECUZIONE GRANGER NON LINEARE + PERMUTATION TEST PER UN SINGOLO TARGET
# ------------------------------------------------------------------------------
def run_nonlinear_granger_for_target(
    df_train: pd.DataFrame,
    target_col: str,
) -> pd.DataFrame:
    target_out_dir = OUTPUT_ROOT_DIR / target_col
    target_out_dir.mkdir(parents=True, exist_ok=True)

    y = df_train[target_col].to_numpy(dtype=float)
    tscv = TimeSeriesSplit(n_splits=N_SPLITS_CV)
    splits = list(tscv.split(df_train))

    # 1. SELEZIONE MODELLO BASELINE NON LINEARE OTTIMALE (p = 1..3) TRAMITE RMSE MEDIO
    baseline_rows = []
    for p in range(1, MAX_LAG + 1):
        ar_cols = [f"{target_col}_lag{l}" for l in range(1, p + 1)]
        X_ar = df_train[ar_cols].to_numpy(dtype=float)
        mean_rmse = evaluate_tscv_rmse(X_ar, y, splits)

        baseline_rows.append(
            {
                "target": target_col,
                "ar_order_p": p,
                "target_lags_included": ";".join(ar_cols),
                "mean_val_rmse": mean_rmse,
                "is_winner": False,
            }
        )

    df_baseline = pd.DataFrame(baseline_rows)
    winner_idx = int(df_baseline["mean_val_rmse"].idxmin())
    df_baseline.loc[winner_idx, "is_winner"] = True
    winner_p = int(df_baseline.loc[winner_idx, "ar_order_p"])
    baseline_rmse = float(df_baseline.loc[winner_idx, "mean_val_rmse"])

    # Salva CSV baseline con solo le colonne necessarie
    df_baseline.to_csv(target_out_dir / "baseline_rmse_selection.csv", index=False)

    print(f"\n{'=' * 82}")
    print(
        f"TARGET: {target_col} | Training obs: {len(df_train)} | "
        f"Baseline vincitore: p={winner_p} (RMSE_val={baseline_rmse:.6f})"
    )
    print(f"{'=' * 82}")

    # 2. VALUTAZIONE BASELINE + 3 LAG DI X E BLOCK-PERMUTATION TEST (B = 500)
    winner_ar_cols = [f"{target_col}_lag{l}" for l in range(1, winner_p + 1)]
    X_base = df_train[winner_ar_cols].to_numpy(dtype=float)

    candidate_features = get_candidate_features_for_target(target_col)
    rng = np.random.default_rng(RANDOM_SEED)

    rmse_comparison_rows = []
    conclusion_rows = []

    for feat_name, feat_lag_cols in candidate_features.items():
        missing_cols = [c for c in feat_lag_cols if c not in df_train.columns]
        if missing_cols:
            raise ValueError(f"Colonne mancanti per '{feat_name}': {missing_cols}")

        X_feat = df_train[feat_lag_cols].to_numpy(dtype=float)
        X_full = np.hstack([X_base, X_feat])

        # RMSE medio in validation con i lag reali di X
        real_rmse = evaluate_tscv_rmse(X_full, y, splits)
        real_improvement = baseline_rmse - real_rmse

        # Se X non riduce nemmeno l'RMSE rispetto alla baseline, p-value = 1.0 senza permutare
        if real_improvement <= 0:
            perm_mean_rmse = baseline_rmse
            perm_std_rmse = 0.0
            n_better_or_equal = N_PERMUTATIONS
            p_value = 1.0
        else:
            perm_rmses = np.empty(N_PERMUTATIONS, dtype=float)
            for b in range(N_PERMUTATIONS):
                X_feat_perm = block_permute_matrix(X_feat, BLOCK_SIZE, rng)
                X_full_perm = np.hstack([X_base, X_feat_perm])
                perm_rmses[b] = evaluate_tscv_rmse(X_full_perm, y, splits)

            perm_mean_rmse = float(np.mean(perm_rmses))
            perm_std_rmse = float(np.std(perm_rmses))
            n_better_or_equal = int(np.sum(perm_rmses <= real_rmse))
            p_value = (1 + n_better_or_equal) / (N_PERMUTATIONS + 1)

        passed_nonlinear = p_value < ALPHA_SIGNIFICANCE

        rmse_comparison_rows.append(
            {
                "target": target_col,
                "feature": feat_name,
                "baseline_mean_val_rmse": baseline_rmse,
                "feature_mean_val_rmse": real_rmse,
                "rmse_improvement": real_improvement,
                "perm_mean_val_rmse": perm_mean_rmse,
                "perm_std_val_rmse": perm_std_rmse,
            }
        )

        conclusion_rows.append(
            {
                "target": target_col,
                "baseline_ar_order": winner_p,
                "feature": feat_name,
                "tested_columns": ";".join(feat_lag_cols),
                "baseline_mean_val_rmse": baseline_rmse,
                "feature_mean_val_rmse": real_rmse,
                "rmse_improvement": real_improvement,
                "perm_mean_val_rmse": perm_mean_rmse,
                "n_perm_better_or_equal": n_better_or_equal,
                "n_permutations": N_PERMUTATIONS,
                "p_value": p_value,
                "nonlinear_significant_005": passed_nonlinear,
                "esito_test_non_lineare": (
                    "GRANGER_CAUSA_NON_LINEARE (p < 0.05)"
                    if passed_nonlinear
                    else "NON_SIGNIFICATIVA_NON_LINEARE"
                ),
            }
        )

        status_str = "PASSA (p < 0.05)" if passed_nonlinear else "non sig."
        print(
            f"  - {feat_name:35s} | RMSE_val={real_rmse:.6f} "
            f"(delta={real_improvement:+.6f}) | RMSE_perm={perm_mean_rmse:.6f} | "
            f"p_perm={p_value:.4f} [{status_str}]"
        )

    df_rmse_comp = pd.DataFrame(rmse_comparison_rows).sort_values(
        "feature_mean_val_rmse"
    ).reset_index(drop=True)
    df_rmse_comp.to_csv(
        target_out_dir / "feature_validation_and_permutation_rmse.csv",
        index=False,
    )

    df_conclusion = pd.DataFrame(conclusion_rows).sort_values(
        "p_value"
    ).reset_index(drop=True)
    df_conclusion.to_csv(
        target_out_dir / "permutation_test_results.csv",
        index=False,
    )

    return df_conclusion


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

    # Crea sul momento i lag fino a 3 mesi indietro per target e incentivi
    cols_to_lag = TARGETS + INCENTIVE_COLS
    for col in cols_to_lag:
        if col not in df.columns:
            raise ValueError(f"Colonna '{col}' non trovata nel dataset.")
        for lag in range(1, MAX_LAG + 1):
            lag_col = f"{col}_lag{lag}"
            if lag_col not in df.columns:
                df[lag_col] = df[col].shift(lag)

    # Allinea tutte le righe valide ed estrae solo il training set (2019-06 -> 2024-12)
    df_clean = df.dropna().reset_index(drop=True)
    df_train = df_clean[
        df_clean["date"] <= pd.to_datetime(TRAIN_END_DATE)
    ].reset_index(drop=True)

    print(f"Dataset caricato: {INPUT_CSV}")
    print(
        f"Training set allineato: {df_train['date'].min().strftime('%Y-%m-%d')} -> "
        f"{df_train['date'].max().strftime('%Y-%m-%d')} ({len(df_train)} mesi)"
    )
    print(f"Cartella output: {OUTPUT_ROOT_DIR}")

    all_conclusions = []
    for target_col in TARGETS:
        df_target_conclusion = run_nonlinear_granger_for_target(df_train, target_col)
        all_conclusions.append(df_target_conclusion)

    df_summary = pd.concat(all_conclusions, ignore_index=True)
    df_summary.to_csv(
        OUTPUT_ROOT_DIR / "permutation_test_summary_all_targets.csv",
        index=False,
    )

    print(
        f"\nElaborazione completata. Tutti i risultati sono salvati in: {OUTPUT_ROOT_DIR}"
    )


if __name__ == "__main__":
    main()