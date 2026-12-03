from pathlib import Path
import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------
# CONFIGURAZIONE PERCORSI E PARAMETRI
# ------------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR.parent / "interim").exists():
    PROJECT_DIR = SCRIPT_DIR.parent
elif (Path.cwd() / "interim").exists():
    PROJECT_DIR = Path.cwd()
else:
    PROJECT_DIR = Path.cwd() / "IT"

INTERIM_DIR = PROJECT_DIR / "interim"
INPUT_CSV = INTERIM_DIR / "stationary_features/features_stationary.csv"
OUTPUT_CSV = INTERIM_DIR / "IT_stationary_lagged_features.csv"
OUTPUT_PARQUET = INTERIM_DIR / "IT_stationary_lagged_features.parquet"

FEATURES_TO_LAG = [
    "cost_petrol_100km_diff1",
    "cost_diesel_100km_diff1",
    "cost_ev_100km_diff1",
    "charging_points_per_100k_diff2",
]
LAGS = [1, 2, 3]
PREFIX = "IT_"


# ------------------------------------------------------------------------------
# TRASFORMAZIONE: SIN/COS MESE, LAG 1-3 E PREFISSO IT_
# ------------------------------------------------------------------------------
def build_it_lagged_dataset(df: pd.DataFrame) -> pd.DataFrame:
    date_col = "date" if "date" in df.columns else "data"
    if date_col not in df.columns:
        raise ValueError("Colonna data ('date' o 'data') non trovata nel CSV di input.")

    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)

    missing = [c for c in FEATURES_TO_LAG if c not in df.columns]
    if missing:
        raise ValueError(f"Colonne da traslare mancanti nel CSV: {missing}")

    # 1. Costruzione delle nuove colonne sostituendo le feature selezionate con lag1, lag2, lag3
    new_cols = {date_col: df[date_col]}

    for col in df.columns:
        if col == date_col:
            continue
        if col in FEATURES_TO_LAG:
            for lag in LAGS:
                new_cols[f"{col}_lag{lag}"] = df[col].shift(lag)
        else:
            new_cols[col] = df[col]

    out = pd.DataFrame(new_cols)

    # 2. Aggiunta delle colonne sin e cos del mese
    month_num = out[date_col].dt.month.astype(float)
    out["month_sin"] = np.sin(2.0 * np.pi * month_num / 12.0).round(6)
    out["month_cos"] = np.cos(2.0 * np.pi * month_num / 12.0).round(6)

    # 3. Rinomina tutte le colonne aggiungendo davanti 'IT_' (tranne la colonna data)
    rename_map = {
        col: f"{PREFIX}{col}"
        for col in out.columns
        if (col not in [date_col , "month_cos", "month_sin"]) and not col.startswith(PREFIX)
    }
    out = out.rename(columns=rename_map)

    return out


# ------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"File CSV di input non trovato: {INPUT_CSV}")

    df_in = pd.read_csv(INPUT_CSV)
    df_out = build_it_lagged_dataset(df_in)

    df_out.to_csv(OUTPUT_CSV, index=False)
    df_out.to_parquet(OUTPUT_PARQUET, index=False)

    print(f"Salvati in {INTERIM_DIR}:")
    print(f" - {OUTPUT_CSV.name}")
    print(f" - {OUTPUT_PARQUET.name}")
    print(f"Dimensioni: {df_out.shape[0]} righe x {df_out.shape[1]} colonne")
    print("Colonne finali:", list(df_out.columns))