from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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

TARGET = "IT_bev_share_diff1"
ALL_TARGETS = ["IT_bev_share_diff1", "IT_hev_share_diff1", "IT_phev_share_diff1"]
TRAIN_END_DATE = "2024-12-01"
ALPHA_SIGNIFICANCE = 0.05

OUTPUT_DM_SUMMARY_CSV = SCRIPT_DIR / f"diebold_mariano_test_B_{TARGET}.csv"

# Versione singola (senza multi-lag) di ciascuna feature esogena candidata (~14 colonne esogene + 3 lag target = 17 totali)
# Nota: costi e colonnine esistono nel CSV solo a partire da _lag1, quindi _lag1 rappresenta la loro versione base.
SINGLE_EXOG_GROUPS: dict[str, list[str]] = {
    "IT_cost_petrol_100km_diff1": ["IT_cost_petrol_100km_diff1_lag1"],
    "IT_cost_diesel_100km_diff1": ["IT_cost_diesel_100km_diff1_lag1"],
    "IT_cost_ev_100km_diff1": ["IT_cost_ev_100km_diff1_lag1"],
    "IT_charging_points_per_100k_diff2": ["IT_charging_points_per_100k_diff2_lag1"],
    "IT_incentive_announced_bev": ["IT_incentive_announced_bev"],
    "IT_incentive_announced_hev": ["IT_incentive_announced_hev"],
    "IT_incentive_announced_phev": ["IT_incentive_announced_phev"],
    "IT_incentive_amount_bev": ["IT_incentive_amount_bev"],
    "IT_incentive_amount_hev": ["IT_incentive_amount_hev"],
    "IT_incentive_amount_phev": ["IT_incentive_amount_phev"],
    "seasonality_month": ["month_sin", "month_cos"],
    "IT_phev_share_diff1_lags": ["IT_phev_share_diff1_lag1"],
    "IT_hev_share_diff1_lags": ["IT_hev_share_diff1_lag1"],
}


# ------------------------------------------------------------------------------
# COSTRUTTORE UNICO ELASTICNET (IDENTICO A BASELINE E TEST A)
# ------------------------------------------------------------------------------
def build_elasticnet_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "enet",
                ElasticNetCV(
                    l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
                    cv=TimeSeriesSplit(n_splits=5),
                    max_iter=10000,
                    random_state=42,
                ),
            ),
        ]
    )


# ------------------------------------------------------------------------------
# VALUTAZIONE EXPANDING WINDOW + SALVATAGGIO CSV NELLA CARTELLA DEDICATA
# ------------------------------------------------------------------------------
def run_expanding_window_experiment(
    df_clean: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    train_end_date: str,
    output_dir: Path,
    model_label: str,
    save_coefs: bool = False,
) -> tuple[pd.DataFrame, dict, dict[str, float]]:
    output_dir.mkdir(parents=True, exist_ok=True)

    train_mask = df_clean["date"] <= pd.to_datetime(train_end_date)
    n_train_init = int(train_mask.sum())
    n_total = len(df_clean)

    y = df_clean[target_col].astype(float).values
    X = df_clean[feature_cols].astype(float).values

    records = []
    coef_matrix = []

    for t in range(n_train_init, n_total):
        model = build_elasticnet_pipeline()
        model.fit(X[:t], y[:t])

        y_pred = float(model.predict(X[t : t + 1])[0])
        y_true = float(y[t])
        error = y_true - y_pred

        enet_step = model.named_steps["enet"]
        coef_matrix.append(enet_step.coef_.copy())

        records.append(
            {
                "date": df_clean["date"].iloc[t].strftime("%Y-%m-%d"),
                "y_true": y_true,
                "y_pred": y_pred,
                "error": error,
                "abs_error": abs(error),
                "sq_error": error ** 2,
                "selected_alpha": float(enet_step.alpha_),
                "selected_l1_ratio": float(enet_step.l1_ratio_),
            }
        )

    df_errors = pd.DataFrame(records)
    rmse = float(np.sqrt(df_errors["sq_error"].mean()))
    mae = float(df_errors["abs_error"].mean())

    coef_arr = np.vstack(coef_matrix)
    mean_abs_coef_map = {
        col: float(np.mean(np.abs(coef_arr[:, idx])))
        for idx, col in enumerate(feature_cols)
    }

    if save_coefs:
        df_coefs = pd.DataFrame(
            [
                {
                    "feature_column": col,
                    "mean_abs_coef": float(np.mean(np.abs(coef_arr[:, idx]))),
                    "mean_signed_coef": float(np.mean(coef_arr[:, idx])),
                    "pct_windows_nonzero": float(np.mean(np.abs(coef_arr[:, idx]) > 1e-8) * 100.0),
                }
                for idx, col in enumerate(feature_cols)
            ]
        ).sort_values("mean_abs_coef", ascending=False)
        df_coefs.to_csv(output_dir / "mean_abs_coefficients.csv", index=False)

    metrics_dict = {
        "model": model_label,
        "target": target_col,
        "n_features": len(feature_cols),
        "features": ";".join(feature_cols),
        "n_train_init": n_train_init,
        "n_test_predictions": len(df_errors),
        "rmse": rmse,
        "mae": mae,
    }
    df_metrics = pd.DataFrame([metrics_dict])

    df_errors.to_csv(output_dir / "monthly_errors.csv", index=False)
    df_metrics.to_csv(output_dir / "metrics.csv", index=False)

    return df_errors, metrics_dict, mean_abs_coef_map


# ------------------------------------------------------------------------------
# TEST DI DIEBOLD-MARIANO HLN PER TEST B (VERIFICA PEGGIORAMENTO SENZA X)
# H1 (una coda): togliere X peggiora l'errore -> Loss(Full - X) > Loss(Full) -> E[d_t] > 0
# ------------------------------------------------------------------------------
def diebold_mariano_hln_test_b(
    e_full: np.ndarray,
    e_minus_x: np.ndarray,
    loss: str = "mse",
    h: int = 1,
) -> dict:
    if loss == "mse":
        d = (e_minus_x ** 2) - (e_full ** 2)
    elif loss == "mae":
        d = np.abs(e_minus_x) - np.abs(e_full)
    else:
        raise ValueError("loss deve essere 'mse' oppure 'mae'")

    T = len(d)
    d_mean = float(np.mean(d))
    gamma_0 = float(np.var(d, ddof=0))

    if gamma_0 <= 1e-16:
        return {
            "mean_loss_degradation": d_mean,
            "dm_hln_stat": 0.0,
            "p_value_one_sided": 1.0,
            "p_value_two_sided": 1.0,
        }

    dm_stat = d_mean / np.sqrt(gamma_0 / T)
    hln_correction = np.sqrt((T + 1 - 2 * h + (h * (h - 1)) / T) / T)
    dm_hln_stat = float(dm_stat * hln_correction)

    # Coda destra: dm_hln_stat > 0 implica che togliere X ha aumentato l'errore
    p_one_sided = float(1.0 - stats.t.cdf(dm_hln_stat, df=T - 1))
    p_two_sided = float(2.0 * (1.0 - stats.t.cdf(abs(dm_hln_stat), df=T - 1)))

    return {
        "mean_loss_degradation": d_mean,
        "dm_hln_stat": dm_hln_stat,
        "p_value_one_sided": p_one_sided,
        "p_value_two_sided": p_two_sided,
    }


# ------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------
def main() -> None:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Dataset non trovato in: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Genera i lag 1, 2, 3 per tutti e 3 i target
    for t_col in ALL_TARGETS:
        for lag in [1, 2, 3]:
            df[f"{t_col}_lag{lag}"] = df[t_col].shift(lag)

    # Allineamento identico a Baseline e Test A (2019-06-01 -> 2026-10-01)
    df_clean = df.dropna().reset_index(drop=True)

    target_hist_cols = [f"{TARGET}_lag{lag}" for lag in [1, 2, 3]]
    all_single_exog_cols = [col for cols in SINGLE_EXOG_GROUPS.values() for col in cols]
    full_feature_cols = target_hist_cols + all_single_exog_cols

    print(f"Dataset: {INPUT_CSV}")
    print(
        f"Periodo: {df_clean['date'].min().strftime('%Y-%m-%d')} -> "
        f"{df_clean['date'].max().strftime('%Y-%m-%d')} ({len(df_clean)} mesi)"
    )
    print(f"Colonne modello FULL (storico target + 14 esogene single-lag): {len(full_feature_cols)}\n")

    # 1. MODELLO COMPLETO DI RIFERIMENTO (FULL SINGLE-LAG)
    full_dir = SCRIPT_DIR / "full_single_lag"
    df_full_err, full_metrics, full_coef_map = run_expanding_window_experiment(
        df_clean=df_clean,
        target_col=TARGET,
        feature_cols=full_feature_cols,
        train_end_date=TRAIN_END_DATE,
        output_dir=full_dir,
        model_label="full_single_lag",
        save_coefs=True,
    )
    e_full = df_full_err["error"].values
    rmse_full = full_metrics["rmse"]
    mae_full = full_metrics["mae"]

    print(
        f"[FULL_SINGLE_LAG] RMSE={rmse_full:.4f} | MAE={mae_full:.4f} -> "
        f"salvato in {full_dir.name}/"
    )

    # 2. TEST B: FULL - SINGOLA FEATURE X
    dm_rows = []
    for feat_name, feat_cols in SINGLE_EXOG_GROUPS.items():
        minus_label = f"full_minus_{feat_name}"
        minus_dir = SCRIPT_DIR / minus_label
        reduced_cols = [c for c in full_feature_cols if c not in feat_cols]

        df_minus_err, minus_metrics, _ = run_expanding_window_experiment(
            df_clean=df_clean,
            target_col=TARGET,
            feature_cols=reduced_cols,
            train_end_date=TRAIN_END_DATE,
            output_dir=minus_dir,
            model_label=minus_label,
            save_coefs=False,
        )

        e_minus = df_minus_err["error"].values
        rmse_minus = minus_metrics["rmse"]
        mae_minus = minus_metrics["mae"]

        dm_mse = diebold_mariano_hln_test_b(e_full, e_minus, loss="mse", h=1)
        dm_mae = diebold_mariano_hln_test_b(e_full, e_minus, loss="mae", h=1)

        # Delta positivo => senza X l'errore e' aumentato (peggioramento)
        rmse_degradation = rmse_minus - rmse_full
        rmse_pct_degradation = (rmse_degradation / rmse_full) * 100.0
        mae_degradation = mae_minus - mae_full
        mae_pct_degradation = (mae_degradation / mae_full) * 100.0

        passed_rmse = (rmse_minus > rmse_full) and (dm_mse["p_value_one_sided"] < ALPHA_SIGNIFICANCE)
        passed_mae = (mae_minus > mae_full) and (dm_mae["p_value_one_sided"] < ALPHA_SIGNIFICANCE)

        mean_abs_beta_in_full = float(np.mean([full_coef_map[c] for c in feat_cols]))

        if passed_rmse or passed_mae:
            decision = "SIGNIFICATIVA_TEST_B (peggioramento significativo senza X)"
        elif mean_abs_beta_in_full <= 1e-8:
            decision = "AZZERATA_IN_FULL (coef=0 nel full; verifica con Test A)"
        elif (rmse_minus > rmse_full) or (mae_minus > mae_full):
            decision = "PEGGIORA_NON_SIGNIFICATIVO (incrocia con Test A)"
        else:
            decision = "NESSUN_PEGGIORAMENTO (incrocia con Test A)"

        dm_rows.append(
            {
                "removed_feature": feat_name,
                "removed_columns": ";".join(feat_cols),
                "mean_abs_coef_in_full": mean_abs_beta_in_full,
                "full_rmse": rmse_full,
                "minus_x_rmse": rmse_minus,
                "rmse_degradation": rmse_degradation,
                "rmse_pct_degradation": rmse_pct_degradation,
                "dm_hln_stat_mse": dm_mse["dm_hln_stat"],
                "p_value_one_sided_mse": dm_mse["p_value_one_sided"],
                "p_value_two_sided_mse": dm_mse["p_value_two_sided"],
                "passed_test_B_rmse_005": passed_rmse,
                "full_mae": mae_full,
                "minus_x_mae": mae_minus,
                "mae_degradation": mae_degradation,
                "mae_pct_degradation": mae_pct_degradation,
                "dm_hln_stat_mae": dm_mae["dm_hln_stat"],
                "p_value_one_sided_mae": dm_mae["p_value_one_sided"],
                "p_value_two_sided_mae": dm_mae["p_value_two_sided"],
                "passed_test_B_mae_005": passed_mae,
                "decision_test_B": decision,
            }
        )

        print(
            f"[{minus_label}] RMSE={rmse_minus:.4f} (p1_worse={dm_mse['p_value_one_sided']:.4f}) | "
            f"MAE={mae_minus:.4f} (p1_worse={dm_mae['p_value_one_sided']:.4f}) | "
            f"|beta|={mean_abs_beta_in_full:.4f}"
        )

    df_dm_summary = pd.DataFrame(dm_rows).sort_values("p_value_one_sided_mse").reset_index(drop=True)
    df_dm_summary.to_csv(OUTPUT_DM_SUMMARY_CSV, index=False)

    print(f"\nRiepilogo Diebold-Mariano Test B salvato in: {OUTPUT_DM_SUMMARY_CSV}")


if __name__ == "__main__":
    main()