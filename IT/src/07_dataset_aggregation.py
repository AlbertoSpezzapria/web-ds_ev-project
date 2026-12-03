from pathlib import Path
import pandas as pd

# ------------------------------------------------------------------------------
# CONFIGURAZIONE PERCORSI E PARAMETRI
# ------------------------------------------------------------------------------
START_DATE = "2019-01-01"
END_DATE = "2026-10-01"
MIN_DAYS_SHARE = 0.5  # Almeno metà dei giorni del mese

SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR.parent / "raw_data").exists():
    PROJECT_DIR = SCRIPT_DIR.parent
elif (Path.cwd() / "raw_data").exists():
    PROJECT_DIR = Path.cwd()
else:
    PROJECT_DIR = Path.cwd() / "IT"

RAW_INCENTIVES = PROJECT_DIR / "raw_data" / "incentive_events_IT.csv"
INTERIM_DIR = PROJECT_DIR / "interim"
OUTPUT_CSV = INTERIM_DIR / "italy_features_aggregated.csv"
OUTPUT_PARQUET = INTERIM_DIR / "italy_features_aggregated.parquet"

TECH_TO_RAW_COL = {
    "bev": "bev_public_max_eur",
    "phev": "phev_public_max_eur",
    "hev": "hev_public_max_eur",
}


# ------------------------------------------------------------------------------
# HELPER DI LETTURA
# ------------------------------------------------------------------------------
def load_interim(rel_stem: str) -> pd.DataFrame:
    parquet_path = INTERIM_DIR / f"{rel_stem}.parquet"
    csv_path = INTERIM_DIR / f"{rel_stem}.csv"

    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        raise FileNotFoundError(f"File intermedio non trovato: {INTERIM_DIR / rel_stem}")

    df["date"] = pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp()
    return (
        df.sort_values("date")
        .drop_duplicates(subset=["date"], keep="last")
        .reset_index(drop=True)
    )


# ------------------------------------------------------------------------------
# IMPORTI ATTIVI E DUMMY ANNUNCIO NON ANCORA ATTIVO PER MOTORIZZAZIONE
# ------------------------------------------------------------------------------
def build_incentive_tech_features(
    events_path: Path, start_date: str, end_date: str
) -> pd.DataFrame:
    if not events_path.exists():
        raise FileNotFoundError(f"File incentivi non trovato: {events_path}")

    date_cols = ["announced_date", "active_from", "active_to", "application_open_date"]
    reg = pd.read_csv(events_path, parse_dates=date_cols)

    last_day = pd.Timestamp(end_date) + pd.offsets.MonthEnd(0)
    reg["active_to"] = reg["active_to"].fillna(last_day)
    reg = reg.sort_values("active_from").reset_index(drop=True)

    days = pd.date_range(start_date, last_day, freq="D")
    month_per_day = days.to_period("M").to_timestamp()
    months_index = pd.date_range(start_date, end_date, freq="MS")

    out = pd.DataFrame({"date": months_index})

    for tech, raw_col in TECH_TO_RAW_COL.items():
        # 1. Importo massimo dell'incentivo attivo in quel mese per la motorizzazione
        daily_active_amt = pd.Series(0.0, index=days)
        for _, r in reg.iterrows():
            val = float(r[raw_col]) if pd.notna(r[raw_col]) else 0.0
            active_mask = (days >= r["active_from"]) & (days <= r["active_to"])
            daily_active_amt[active_mask] = daily_active_amt[active_mask].clip(lower=val)

        monthly_amt = (
            daily_active_amt.groupby(month_per_day)
            .max()
            .reindex(months_index)
            .astype("int64")
            .to_numpy()
        )
        out[f"incentive_amount_{tech}"] = monthly_amt

        # 2. Dummy = 1 sse per almeno metà mese c'è un incentivo annunciato ma non ancora attivo
        dummy_vals = []
        for m_start in months_index:
            m_end = m_start + pd.offsets.MonthEnd(0)
            m_days = pd.date_range(m_start, m_end, freq="D")

            ann_not_active = pd.Series(False, index=m_days)
            for _, r in reg.iterrows():
                val = float(r[raw_col]) if pd.notna(r[raw_col]) else 0.0
                if pd.notna(r["announced_date"]) and val > 0:
                    cond = (m_days >= r["announced_date"]) & (m_days < r["active_from"])
                    ann_not_active |= cond

            dummy_vals.append(int(ann_not_active.mean() >= MIN_DAYS_SHARE))

        out[f"incentive_announced_{tech}"] = pd.Series(dummy_vals, dtype="int64")

    return out


# ------------------------------------------------------------------------------
# AGGREGAZIONE DATASET FINALE IN INTERIM
# ------------------------------------------------------------------------------
def build_aggregated_dataset() -> pd.DataFrame:
    df_ev = load_interim("ev_registration_shares/italy_ev_monthly")
    df_fuel = load_interim("fuel_prices/italy_fuel_prices")
    df_elec = load_interim("electricity_prices/italy_electricity_prices")
    df_cp = load_interim("charging_points/italy_charging_points")
    df_inc = build_incentive_tech_features(RAW_INCENTIVES, START_DATE, END_DATE)

    df = (
        df_ev[["date", "bev_share", "phev_share", "hev_share"]]
        .merge(
            df_fuel[["date", "cost_petrol_100km", "cost_diesel_100km"]],
            on="date",
            how="left",
            validate="one_to_one",
        )
        .merge(
            df_elec[["date", "cost_ev_100km"]],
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
            df_inc,
            on="date",
            how="left",
            validate="one_to_one",
        )
    )

    ordered_cols = [
        "date",
        "bev_share",
        "phev_share",
        "hev_share",
        "cost_petrol_100km",
        "cost_diesel_100km",
        "cost_ev_100km",
        "charging_points_per_100k",
        "incentive_announced_bev",
        "incentive_announced_hev",
        "incentive_announced_phev",
        "incentive_amount_bev",
        "incentive_amount_hev",
        "incentive_amount_phev",
    ]

    if df[ordered_cols].isna().any().any():
        raise ValueError("Valori NaN rilevati dopo il merge: verifica le date dei file intermedi.")

    return df[ordered_cols]


# ------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    df_final = build_aggregated_dataset()
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    df_final.to_csv(OUTPUT_CSV, index=False)
    df_final.to_parquet(OUTPUT_PARQUET, index=False)

    print(f"Salvato in: {OUTPUT_CSV.resolve()} ({df_final.shape[0]} righe x {df_final.shape[1]} colonne)")
    print(df_final.head(5).to_string(index=False))