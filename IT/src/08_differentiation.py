from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")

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
INPUT_CSV = INTERIM_DIR / "italy_features_aggregated.csv"
OUTPUT_CSV = INTERIM_DIR / "italy_features_stationary.csv"
OUTPUT_PARQUET = INTERIM_DIR / "italy_features_stationary.parquet"

ALPHA = 0.05
MAX_DIFF_ORDER = 4


# ------------------------------------------------------------------------------
# FILTRO COLONNE DA ESCLUDERE E TEST ADF + KPSS
# ------------------------------------------------------------------------------
def is_excluded_incentive_feature(col_name: str) -> bool:
    return ("incentive_amount" in col_name) or ("incentive_announced" in col_name)


def adf_kpss_stationary(series: pd.Series, alpha: float = ALPHA) -> tuple[float, float, bool]:
    clean = series.dropna().astype(float)
    if len(clean) < 10:
        return np.nan, np.nan, False
    adf_p = float(adfuller(clean, autolag="AIC")[1])
    kpss_p = float(kpss(clean, regression="c", nlags="auto")[1])
    return adf_p, kpss_p, (adf_p < alpha) and (kpss_p >= alpha)


# ------------------------------------------------------------------------------
# ITERAZIONE TEST + DIFFERENZIAZIONE SENZA RIMUOVERE RIGHE
# ------------------------------------------------------------------------------
def build_stationary_dataset(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    if "date" in df.columns:
        out["date"] = df["date"]

    feature_cols = [c for c in df.columns if c != "date"]

    for col in feature_cols:
        if is_excluded_incentive_feature(col):
            out[col] = df[col]
            print(f"[SKIP]  {col} -> mantenuta invariata")
            continue

        s = df[col].astype(float)
        adf_0, kpss_0, ok_0 = adf_kpss_stationary(s)

        if ok_0:
            out[col] = s
            print(f"[I(0)]  {col} -> già stazionaria (ADF p={adf_0:.4f}, KPSS p={kpss_0:.4f})")
            continue

        curr = s.copy()
        stationary_found = False

        for d in range(1, MAX_DIFF_ORDER + 1):
            curr = curr.diff()
            adf_d, kpss_d, ok_d = adf_kpss_stationary(curr)

            if ok_d:
                new_col = f"{col}_diff{d}"
                out[new_col] = curr
                print(
                    f"[I({d})]  {col} -> {new_col} "
                    f"(ADF p={adf_d:.4f}, KPSS p={kpss_d:.4f}, NaN iniziali={curr.isna().sum()})"
                )
                stationary_found = True
                break

        if not stationary_found:
            fallback_col = f"{col}_diff{MAX_DIFF_ORDER}"
            out[fallback_col] = curr
            print(
                f"[WARN]  {col} -> non stazionaria entro d={MAX_DIFF_ORDER}; "
                f"salvata come {fallback_col}"
            )

    return out


# ------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"File CSV di input non trovato: {INPUT_CSV}")

    df_in = pd.read_csv(INPUT_CSV)
    if "date" in df_in.columns:
        df_in["date"] = pd.to_datetime(df_in["date"])
        df_in = df_in.sort_values("date").reset_index(drop=True)

    df_stationary = build_stationary_dataset(df_in)
    feature_cols = [c for c in df_stationary.columns if c != "date"]
    df_stationary[feature_cols] = df_stationary[feature_cols].round(4)


    df_stationary.to_csv(OUTPUT_CSV, index=False)
    df_stationary.to_parquet(OUTPUT_PARQUET, index=False)

    print(f"\nSalvati in {INTERIM_DIR}:")
    print(f" - {OUTPUT_CSV.name}")
    print(f" - {OUTPUT_PARQUET.name}")
    print(f"Dimensioni: {df_stationary.shape[0]} righe x {df_stationary.shape[1]} colonne")
    print("Colonne finali:", list(df_stationary.columns))