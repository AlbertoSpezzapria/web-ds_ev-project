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

# Risale fino a IT/interim/final_dataset/IT_final_dataset.csv
IT_DIR = next(
    (p for p in [SCRIPT_DIR, *SCRIPT_DIR.parents] if (p / "interim" / "final_dataset" / "IT_final_dataset.csv").exists()),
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

OUTPUT_DM_SUMMARY_CSV = SCRIPT_DIR / f"diebold_mariano_test_A_{TARGET}.csv"

# Definizione gruppi di feature candidate per Test A (incentivi singolarmente)
FEATURE_GROUPS: dict[str, list[str]] = {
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
    "IT_incentive_announced_bev": ["IT_incentive_announced_bev"],
    "IT_incentive_announced_hev": ["IT_incentive_announced_hev"],
    "IT_incentive_announced_phev": ["IT_incentive_announced_phev"],
    "IT_incentive_amount_bev": ["IT_incentive_amount_bev"],
    "IT_incentive_amount_hev": ["IT_incentive_amount_hev"],
    "IT_incentive_amount_phev": ["IT_incentive_amount_phev"],
    "seasonality_month": ["month_sin", "month_cos"],
    "IT_phev_share_diff1_lags": [
        "IT_phev_share_diff1_lag1",
        "IT_phev_share_diff1_lag2",
        "IT_phev_share_diff1_lag3",
    ],
    "IT_hev_share_diff1_lags": [
        "IT_hev_share_diff1_lag1",
        "IT_hev_share_diff1_lag2",
        "IT_hev_share_diff1_lag3",
    ],
}


# ------------------------------------------------------------------------------
# COSTRUTTORE UNICO ELASTICNET (IDENTICO PER BASELINE, TEST A, FULL E TEST B)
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
# VALUTAZIONE EXPANDING WINDOW + SALVATAGGIO OUTPUT NELLA CARTELLA DEDICATA
# ------------------------------------------------------------------------------
def run_expanding_window_experiment(
    df_clean: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    train_end_date: str,
    output_dir: Path,
    model_label: str,
) -> tuple[pd.DataFrame, dict]:
    output_dir.mkdir(parents=True, exist_ok=True)

    train_mask = df_clean["date"] <= pd.to_datetime(train_end_date)
    n_train_init = int(train_mask.sum())
    n_total = len(df_clean)

    y = df_clean[target_col].astype(float).values
    X = df_clean[feature_cols].astype(float).values

    records = []
    for t in range(n_train_init, n_total):
        model = build_elasticnet_pipeline()
        model.fit(X[:t], y[:t])

        y_pred = float(model.predict(X[t : t + 1])[0])
        y_true = float(y[t])
        error = y_true - y_pred

        enet_step = model.named_steps["enet"]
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

    return df_errors, metrics_dict


# ------------------------------------------------------------------------------
# TEST DI DIEBOLD-MARIANO CON CORREZIONE HLN (HARVEY-LEYBOURNE-NEWBOLD)
# H1 (una coda): il modello candidato ha errore inferiore alla baseline (E[d_t] > 0)
# ------------------------------------------------------------------------------
def diebold_mariano_hln(
    e_base: np.ndarray,
    e_cand: np.ndarray,
    loss: str = "mse",
    h: int = 1,
) -> dict:
    if loss == "mse":
        d = (e_base ** 2) - (e_cand ** 2)
    elif loss == "mae":
        d = np.abs(e_base) - np.abs(e_cand)
    else:
        raise ValueError("loss deve essere 'mse' oppure 'mae'")

    T = len(d)
    d_mean = float(np.mean(d))
    gamma_0 = float(np.var(d, ddof=0))

    if gamma_0 <= 1e-16:
        return {
            "mean_loss_diff": d_mean,
            "dm_hln_stat": 0.0,
            "p_value_one_sided": 1.0,
            "p_value_two_sided": 1.0,
        }

    # Per h = 1 (1-step-ahead), la varianza asintotica di d_bar e' gamma_0 / T
    dm_stat = d_mean / np.sqrt(gamma_0 / T)
    hln_correction = np.sqrt((T + 1 - 2 * h + (h * (h - 1)) / T) / T)
    dm_hln_stat = float(dm_stat * hln_correction)

    # Coda destra: dm_hln_stat > 0 implica perdita baseline > perdita candidato
    p_one_sided = float(1.0 - stats.t.cdf(dm_hln_stat, df=T - 1))
    p_two_sided = float(2.0 * (1.0 - stats.t.cdf(abs(dm_hln_stat), df=T - 1)))

    return {
        "mean_loss_diff": d_mean,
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

    # Genera i lag 1, 2, 3 per tutti e 3 i target (storico di bev_share + lag degli altri target)
    for t_col in ALL_TARGETS:
        for lag in [1, 2, 3]:
            df[f"{t_col}_lag{lag}"] = df[t_col].shift(lag)

    # Allineamento senza NaN (2019-06-01 -> 2026-10-01)
    df_clean = df.dropna().reset_index(drop=True)

    base_feature_cols = [f"{TARGET}_lag{lag}" for lag in [1, 2, 3]]

    print(f"Dataset: {INPUT_CSV}")
    print(
        f"Periodo: {df_clean['date'].min().strftime('%Y-%m-%d')} -> "
        f"{df_clean['date'].max().strftime('%Y-%m-%d')} ({len(df_clean)} mesi)\n"
    )

    # 1. BASELINE (solo storico di bev_share)
    baseline_dir = SCRIPT_DIR / "baseline"
    df_base_err, base_metrics = run_expanding_window_experiment(
        df_clean=df_clean,
        target_col=TARGET,
        feature_cols=base_feature_cols,
        train_end_date=TRAIN_END_DATE,
        output_dir=baseline_dir,
        model_label="baseline",
    )
    e_base = df_base_err["error"].values
    rmse_base = base_metrics["rmse"]
    mae_base = base_metrics["mae"]

    print(f"[BASELINE] RMSE={rmse_base:.4f} | MAE={mae_base:.4f} -> salvato in {baseline_dir.name}/")

    # 2. TEST A: BASELINE + SINGOLA FEATURE X
    dm_rows = []
    for feat_name, feat_cols in FEATURE_GROUPS.items():
        missing = [c for c in feat_cols if c not in df_clean.columns]
        if missing:
            raise ValueError(f"Colonne mancanti per '{feat_name}': {missing}")

        cand_label = f"baseline+{feat_name}"
        cand_dir = SCRIPT_DIR / cand_label
        cand_cols = base_feature_cols + feat_cols

        df_cand_err, cand_metrics = run_expanding_window_experiment(
            df_clean=df_clean,
            target_col=TARGET,
            feature_cols=cand_cols,
            train_end_date=TRAIN_END_DATE,
            output_dir=cand_dir,
            model_label=cand_label,
        )

        e_cand = df_cand_err["error"].values
        rmse_cand = cand_metrics["rmse"]
        mae_cand = cand_metrics["mae"]

        dm_mse = diebold_mariano_hln(e_base, e_cand, loss="mse", h=1)
        dm_mae = diebold_mariano_hln(e_base, e_cand, loss="mae", h=1)

        rmse_delta = rmse_cand - rmse_base
        rmse_pct_change = (rmse_delta / rmse_base) * 100.0
        mae_delta = mae_cand - mae_base
        mae_pct_change = (mae_delta / mae_base) * 100.0

        passed_rmse = (rmse_cand < rmse_base) and (dm_mse["p_value_one_sided"] < ALPHA_SIGNIFICANCE)
        passed_mae = (mae_cand < mae_base) and (dm_mae["p_value_one_sided"] < ALPHA_SIGNIFICANCE)

        if passed_rmse or passed_mae:
            decision = "PROMOSSA_TEST_A (verifica ridondanza in Test B)"
        elif (rmse_cand < rmse_base) or (mae_cand < mae_base):
            decision = "MIGLIORA_NON_SIGNIFICATIVO (rinvia a Test B)"
        else:
            decision = "PEGGIORA_O_NEUTRA (rinvia a Test B per effetti congiunti)"

        dm_rows.append(
            {
                "feature": feat_name,
                "added_columns": ";".join(feat_cols),
                "baseline_rmse": rmse_base,
                "candidate_rmse": rmse_cand,
                "rmse_diff": rmse_delta,
                "rmse_pct_change": rmse_pct_change,
                "dm_hln_stat_mse": dm_mse["dm_hln_stat"],
                "p_value_one_sided_mse": dm_mse["p_value_one_sided"],
                "p_value_two_sided_mse": dm_mse["p_value_two_sided"],
                "passed_test_A_rmse_005": passed_rmse,
                "baseline_mae": mae_base,
                "candidate_mae": mae_cand,
                "mae_diff": mae_delta,
                "mae_pct_change": mae_pct_change,
                "dm_hln_stat_mae": dm_mae["dm_hln_stat"],
                "p_value_one_sided_mae": dm_mae["p_value_one_sided"],
                "p_value_two_sided_mae": dm_mae["p_value_two_sided"],
                "passed_test_A_mae_005": passed_mae,
                "decision_test_A": decision,
            }
        )

        print(
            f"[{cand_label}] RMSE={rmse_cand:.4f} (p1={dm_mse['p_value_one_sided']:.4f}) | "
            f"MAE={mae_cand:.4f} (p1={dm_mae['p_value_one_sided']:.4f})"
        )

    df_dm_summary = pd.DataFrame(dm_rows).sort_values("p_value_one_sided_mse").reset_index(drop=True)
    df_dm_summary.to_csv(OUTPUT_DM_SUMMARY_CSV, index=False)

    print(f"\nRiepilogo Diebold-Mariano salvato in: {OUTPUT_DM_SUMMARY_CSV}")


if __name__ == "__main__":
    main()