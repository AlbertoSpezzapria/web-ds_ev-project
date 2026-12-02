from pathlib import Path
import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------
# CONFIGURAZIONE PERCORSI E PARAMETRI
# ------------------------------------------------------------------------------
BASE_DIR = (
    Path(__file__).resolve().parent.parent
    if "__file__" in globals()
    else Path.cwd()
)

PROCESSED_DIR = BASE_DIR / "processed"
INPUT_CSV = PROCESSED_DIR / "features_stationary.csv"
OUTPUT_CSV = PROCESSED_DIR / "features_lagged.csv"
OUTPUT_PARQUET = PROCESSED_DIR / "features_lagged.parquet"

LAGS = [0, 1, 2, 3]
DROP_INCOMPLETE_LAGS = True  # Rimuove le prime max(LAGS) righe con NaN dovuti allo shift


# ------------------------------------------------------------------------------
# CREAZIONE LAG E FEATURE STAGIONALI (SIN / COS DEI MESI)
# ------------------------------------------------------------------------------
def add_lags_and_seasonality(df: pd.DataFrame, lags: list[int] = LAGS) -> pd.DataFrame:
    if "date" not in df.columns:
        raise ValueError("La colonna 'date' è obbligatoria per ordinare la serie e calcolare sin/cos dei mesi.")

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    feature_cols = [c for c in df.columns if c != "date"]
    lagged_blocks = {"date": df["date"]}

    # Per ogni feature crea i lag 0, 1, 2 e 3 mesi
    for col in feature_cols:
        for lag in lags:
            lagged_blocks[f"{col}_lag{lag}"] = df[col].shift(lag)

    out_df = pd.DataFrame(lagged_blocks)

    # Codifica ciclica del mese dell'anno (periodo = 12 mesi)
    month_num = out_df["date"].dt.month.astype(float)
    out_df["month_sin"] = np.sin(2.0 * np.pi * month_num / 12.0).round(6)
    out_df["month_cos"] = np.cos(2.0 * np.pi * month_num / 12.0).round(6)

    if DROP_INCOMPLETE_LAGS and lags:
        max_lag = max(lags)
        out_df = out_df.iloc[max_lag:].reset_index(drop=True)

    return out_df


# ------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"File CSV di input non trovato: {INPUT_CSV}")

    df_stationary = pd.read_csv(INPUT_CSV)
    df_lagged = add_lags_and_seasonality(df_stationary, lags=LAGS)

    df_lagged.to_csv(OUTPUT_CSV, index=False)
    df_lagged.to_parquet(OUTPUT_PARQUET, index=False)

    print(f"Salvato dataset laggato in:\n - {OUTPUT_CSV}\n - {OUTPUT_PARQUET}")
    print(f"Dimensioni finali: {df_lagged.shape[0]} righe x {df_lagged.shape[1]} colonne")
    print("Ultimi 5 nomi colonna:", list(df_lagged.columns[-5:]))