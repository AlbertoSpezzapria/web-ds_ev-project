from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------------------
# CONFIGURAZIONE PERCORSI E PARAMETRI
# ------------------------------------------------------------------------------
BASE_DIR = (
    Path(__file__).resolve().parent.parent
    if "__file__" in globals()
    else Path.cwd()
)

PROCESSED_DIR = BASE_DIR / "processed"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

INPUT_PARQUET = PROCESSED_DIR / "features_no_diff.parquet"
INPUT_CSV = PROCESSED_DIR / "features_no_diff.csv"

OUTPUT_PARQUET = PROCESSED_DIR / "features_stationary.parquet"
OUTPUT_CSV = PROCESSED_DIR / "features_stationary.csv"
REPORT_CSV = REPORTS_DIR / "stationarity_differencing_report.csv"

ALPHA = 0.05
MAX_DIFF_ORDER = 4
TRAIN_END = None  # Imposta es. "2024-12-01" se vuoi determinare l'ordine d solo sul training set


# ------------------------------------------------------------------------------
# HELPER DI LETTURA E TEST STATISTICI
# ------------------------------------------------------------------------------
def load_features_no_diff() -> pd.DataFrame:
    if INPUT_PARQUET.exists():
        df = pd.read_parquet(INPUT_PARQUET)
    elif INPUT_CSV.exists():
        df = pd.read_csv(INPUT_CSV)
    else:
        raise FileNotFoundError(
            f"File non trovato né in {INPUT_PARQUET} né in {INPUT_CSV}"
        )

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)

    return df


def is_dummy_column(col_name: str, series: pd.Series) -> bool:
    if col_name.lower().startswith("dummy_") or col_name.lower().endswith("_dummy"):
        return True
    unique_vals = set(series.dropna().unique())
    return unique_vals.issubset({0, 1, 0.0, 1.0})


def adf_kpss_test(series: pd.Series, alpha: float = ALPHA) -> tuple[float, float, bool]:
    clean = series.dropna().astype(float)
    adf_p = float(adfuller(clean, autolag="AIC")[1])
    kpss_p = float(kpss(clean, regression="c", nlags="auto")[1])
    is_stationary = (adf_p < alpha) and (kpss_p >= alpha)
    return adf_p, kpss_p, is_stationary


# ------------------------------------------------------------------------------
# DIFFERENZIAZIONE ITERATIVA FINO ALLA STAZIONARIETÀ
# ------------------------------------------------------------------------------
def transform_to_stationary(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if TRAIN_END is not None and "date" in df.columns:
        test_mask = df["date"] <= pd.to_datetime(TRAIN_END)
    else:
        test_mask = pd.Series(True, index=df.index)

    out_df = pd.DataFrame(index=df.index)
    if "date" in df.columns:
        out_df["date"] = df["date"]

    report_rows = []
    max_applied_order = 0

    feature_cols = [c for c in df.columns if c != "date"]

    for col in feature_cols:
        s_full = df[col]

        # 1. Ignora le dummy esogene (mantenute in livelli 0/1)
        if is_dummy_column(col, s_full):
            out_df[col] = s_full
            report_rows.append({
                "feature": col,
                "output_column": col,
                "tipo_variabile": "dummy",
                "grado_differenziazione": "nessuna (dummy)",
                "adf_p_iniziale": np.nan,
                "kpss_p_iniziale": np.nan,
                "adf_p_finale": np.nan,
                "kpss_p_finale": np.nan,
                "stazionaria": "Ignorata (mantenuta 0/1)",
            })
            continue

        s_num = s_full.astype(float)
        adf_0, kpss_0, ok_0 = adf_kpss_test(s_num[test_mask])

        # 2. Già stazionaria nei livelli (d = 0)
        if ok_0:
            new_col = f"{col}_level"
            out_df[new_col] = s_num
            report_rows.append({
                "feature": col,
                "output_column": new_col,
                "tipo_variabile": "continua",
                "grado_differenziazione": 0,
                "adf_p_iniziale": round(adf_0, 4),
                "kpss_p_iniziale": round(kpss_0, 4),
                "adf_p_finale": round(adf_0, 4),
                "kpss_p_finale": round(kpss_0, 4),
                "stazionaria": "Sì (livelli I(0))",
            })
            continue

        # 3. Differenziazione iterativa d = 1, 2, ..., MAX_DIFF_ORDER
        curr_series = s_num.copy()
        achieved = False

        for d in range(1, MAX_DIFF_ORDER + 1):
            curr_series = curr_series.diff()
            adf_d, kpss_d, ok_d = adf_kpss_test(curr_series[test_mask])

            if ok_d:
                new_col = f"{col}_diff{d}"
                out_df[new_col] = curr_series.round(6)
                max_applied_order = max(max_applied_order, d)
                report_rows.append({
                    "feature": col,
                    "output_column": new_col,
                    "tipo_variabile": "continua",
                    "grado_differenziazione": d,
                    "adf_p_iniziale": round(adf_0, 4),
                    "kpss_p_iniziale": round(kpss_0, 4),
                    "adf_p_finale": round(adf_d, 4),
                    "kpss_p_finale": round(kpss_d, 4),
                    "stazionaria": f"Sì (diff {d} - I({d}))",
                })
                achieved = True
                break

        if not achieved:
            new_col = f"{col}_diff{MAX_DIFF_ORDER}"
            out_df[new_col] = curr_series.round(6)
            max_applied_order = max(max_applied_order, MAX_DIFF_ORDER)
            report_rows.append({
                "feature": col,
                "output_column": new_col,
                "tipo_variabile": "continua",
                "grado_differenziazione": f">{MAX_DIFF_ORDER}",
                "adf_p_iniziale": round(adf_0, 4),
                "kpss_p_iniziale": round(kpss_0, 4),
                "adf_p_finale": round(adf_d, 4),
                "kpss_p_finale": round(kpss_d, 4),
                "stazionaria": "No (verifica break strutturale)",
            })

    # Rimuove le prime 'max_applied_order' righe iniziali con NaN dovuti alla differenziazione
    if max_applied_order > 0:
        out_df = out_df.iloc[max_applied_order:].reset_index(drop=True)

    report_df = pd.DataFrame(report_rows)
    return out_df, report_df


# ------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    df_raw = load_features_no_diff()
    df_stat, df_report = transform_to_stationary(df_raw)

    df_report.to_csv(REPORT_CSV, index=False)
    df_stat.to_csv(OUTPUT_CSV, index=False)
    df_stat.to_parquet(OUTPUT_PARQUET, index=False)

    print(f"Report salvato in: {REPORT_CSV}\n")
    print(df_report.to_string(index=False))

    print(f"\nDataset stazionario salvato in:")
    print(f" - {OUTPUT_CSV}")
    print(f" - {OUTPUT_PARQUET}")
    print(f"Dimensioni finali: {df_stat.shape[0]} righe x {df_stat.shape[1]} colonne")
    print("Colonne finali:", list(df_stat.columns))