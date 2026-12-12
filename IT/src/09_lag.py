from pathlib import Path
import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------
# CONFIGURAZIONE PERCORSI
# ------------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent

IT_DIR = next(
    (
        p
        for p in [SCRIPT_DIR, *SCRIPT_DIR.parents]
        if (p / "interim" / "stationary_features" / "features_stationary.csv").exists()
    ),
    None,
)

if IT_DIR is not None:
    INPUT_CSV = IT_DIR / "interim" / "stationary_features" / "features_stationary.csv"
    OUTPUT_CSV = IT_DIR / "interim" / "final_dataset" / "italy_model_dataset.csv"
    OUTPUT_PARQUET = IT_DIR / "interim" / "final_dataset" / "italy_model_dataset.parquet"
else:
    INPUT_CSV = (
        Path.cwd()
        / "IT"
        / "interim"
        / "stationary_features"
        / "features_stationary.csv"
    )
    OUTPUT_CSV = (
        Path.cwd() / "IT" / "interim" / "final_dataset" / "italy_model_dataset.csv"
    )

TARGETS = [
    "bev_share_diff1",
    "phev_share_diff1",
    "hev_share_diff1",
]

CALENDAR_COLS = ["date", "month_sin", "month_cos"]
LAGS = [1, 2, 3]
START_DATE = "2019-06-01"


# ------------------------------------------------------------------------------
# COSTRUZIONE DATASET FINALE ALLINEATO ALLA STRUTTURA GERMANIA
# ------------------------------------------------------------------------------
def build_italy_model_dataset() -> None:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"File non trovato: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Identifica tutte le feature escludendo date, variabili calendario e target
    feature_cols = [
        col for col in df.columns if col not in CALENDAR_COLS + TARGETS
    ]

    # Costruisce il dataframe finale seguendo esattamente l'ordine colonne di germany_model_dataset.csv:
    # 1. date
    # 2. valori contemporanei dei 3 target
    # 3. lag 1..3 per ciascun target (raggruppati per target)
    # 4. lag 1..3 per ciascuna feature (solo versioni laggate, senza valore contemporaneo)
    # 5. month_sin, month_cos
    out_data: dict[str, pd.Series] = {"date": df["date"]}

    # Target contemporanei
    for target in TARGETS:
        if target not in df.columns:
            raise ValueError(f"Colonna target mancante: '{target}'")
        out_data[target] = df[target]

    # Lag 1, 2, 3 dei target
    for target in TARGETS:
        for lag in LAGS:
            out_data[f"{target}_lag{lag}"] = df[target].shift(lag)

    # Lag 1, 2, 3 delle feature
    for feat in feature_cols:
        for lag in LAGS:
            out_data[f"{feat}_lag{lag}"] = df[feat].shift(lag)

    df_out = pd.DataFrame(out_data)

    # Variabili cicliche di calendario (identica formula usata nel dataset Germania)
    months = df_out["date"].dt.month
    df_out["month_sin"] = np.round(np.sin(2 * np.pi * months / 12), 5)
    df_out["month_cos"] = np.round(np.cos(2 * np.pi * months / 12), 5)

    # Filtra a partire da giugno 2019 per eliminare i mesi iniziali con NaN dovuti ai lag
    df_out = df_out[df_out["date"] >= pd.to_datetime(START_DATE)].reset_index(drop=True)

    # Verifica integrita' (zero valori mancanti)
    if df_out.isna().any().any():
        null_cols = df_out.columns[df_out.isna().any()].tolist()
        raise ValueError(f"Sono presenti valori NaN residui nelle colonne: {null_cols}")

    df_out["date"] = df_out["date"].dt.strftime("%Y-%m-%d")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    #df_out.to_csv(OUTPUT_CSV, index=False)


    df_out.to_csv(OUTPUT_CSV, index=False)
    df_out.to_parquet(OUTPUT_PARQUET, index=False)

    print(f"Dataset salvato con successo in: {OUTPUT_CSV}")
    print(f"Dimensioni: {df_out.shape[0]} righe x {df_out.shape[1]} colonne")
    print(f"Intervallo temporale: {df_out['date'].min()} -> {df_out['date'].max()}")
    print("Colonne generate:")
    for col in df_out.columns:
        print(f"  - {col}")


if __name__ == "__main__":
    build_italy_model_dataset()