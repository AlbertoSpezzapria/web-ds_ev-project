from pathlib import Path
import pandas as pd

# ------------------------------------------------------------------------------
# CONFIGURAZIONE PERCORSI
# ------------------------------------------------------------------------------
BASE_DIR = (
    Path(__file__).resolve().parent.parent
    if "__file__" in globals()
    else Path.cwd()
)

INTERIM_DIR = BASE_DIR / "interim"
OUTPUT_DIR = BASE_DIR / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------------------
# HELPER DI LETTURA
# ------------------------------------------------------------------------------
def load_interim_table(rel_stem: str) -> pd.DataFrame:
    parquet_path = INTERIM_DIR / f"{rel_stem}.parquet"
    csv_path = INTERIM_DIR / f"{rel_stem}.csv"

    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        raise FileNotFoundError(
            f"Tabella non trovata né in .parquet né in .csv: {INTERIM_DIR / rel_stem}"
        )

    df["date"] = pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp()
    return (
        df.sort_values("date")
        .drop_duplicates(subset=["date"], keep="last")
        .reset_index(drop=True)
    )


# ------------------------------------------------------------------------------
# COMPOSIZIONE DATASET FINALE (12 FEATURE + DATE)
# ------------------------------------------------------------------------------
def build_dataset() -> pd.DataFrame:
    df_ev = load_interim_table("ev_registration_shares/italy_ev_monthly")
    df_fuel = load_interim_table("fuel_prices/italy_fuel_prices")
    df_elec = load_interim_table("electricity_prices/italy_electricity_prices")
    df_cp = load_interim_table("charging_points/italy_charging_points")
    df_inc_amt = load_interim_table("incentives/incentive_amounts")
    df_inc_ann = load_interim_table("incentives/incentive_announced")

    df = (
        df_ev[["date", "bev_share", "phev_share", "hev_share"]]
        .merge(
            df_fuel[["date", "cost_petrol_100km", "cost_diesel_100km"]],
            on="date",
            how="left",
            validate="one_to_one",
        )
        .merge(
            df_elec[
                [
                    "date",
                    "elec_domestic_price_eur_kwh",
                    "cost_ev_100km",
                    "cost_phev_100km",
                    "cost_hev_100km",
                ]
            ],
            on="date",
            how="left",
            validate="one_to_one",
        )
        .merge(
            df_cp[["date", "charging_points_per_100k"]],
            on="date",
            how="left",
            validate="one_to_one",
        )
        .merge(
            df_inc_amt[
                [
                    "date",
                    "incentive_amount_bev_eur",
                    "incentive_amount_phev_eur",
                    "incentive_amount_hev_eur",
                ]
            ],
            on="date",
            how="left",
            validate="one_to_one",
        )
        .merge(
            df_inc_ann[["date", "incentive_announced_dummy"]],
            on="date",
            how="left",
            validate="one_to_one",
        )
    )

    # Costo elettrico puro domestico per 100 km (18 kWh/100km * tariffa domestica)
    # distinto da cost_ev_100km (che usa il mix 80% domestica / 20% colonnina pubblica)
    df["cost_electric_100km"] = (df["elec_domestic_price_eur_kwh"] * 18.0).round(2)

    # Dummy = 1 se nel mese è attivo un incentivo pubblico (BEV, PHEV o HEV > 0)
    df["dummy_incentives_amount"] = (
        (
            df["incentive_amount_bev_eur"]
            + df["incentive_amount_phev_eur"]
            + df["incentive_amount_hev_eur"]
        )
        > 0
    ).astype("int64")

    df = df.rename(
        columns={
            "bev_share": "ev_shares",
            "phev_share": "phev_shares",
            "hev_share": "hev_shares",
            "charging_points_per_100k": "charging_points_per_100k_population",
            "incentive_announced_dummy": "dummy_incentive_announced",
        }
    )

    final_cols = [
        "date",
        "ev_shares",
        "phev_shares",
        "hev_shares",
        "cost_petrol_100km",
        "cost_diesel_100km",
        "cost_electric_100km",
        "cost_ev_100km",
        "cost_phev_100km",
        "cost_hev_100km",
        "charging_points_per_100k_population",
        "dummy_incentives_amount",
        "dummy_incentive_announced",
    ]

    if df[final_cols].isna().any().any():
        raise ValueError("Valori NaN rilevati nel dataset finale: controlla l'allineamento delle date.")

    return df[final_cols]


# ------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    df_final = build_dataset()

    csv_out = OUTPUT_DIR / "italy_dataset.csv"
    parquet_out = OUTPUT_DIR / "italy_dataset.parquet"

    df_final.to_csv(csv_out, index=False)
    df_final.to_parquet(parquet_out, index=False)

    print(f"Dataset salvato ({df_final.shape[0]} mesi x {df_final.shape[1]} colonne):")
    print(df_final.head(5).to_string(index=False))