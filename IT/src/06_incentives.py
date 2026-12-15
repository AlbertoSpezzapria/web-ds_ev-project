from pathlib import Path
import pandas as pd

# ------------------------------------------------------------------------------
# CONFIGURAZIONE E PERCORSI
# ------------------------------------------------------------------------------
START_DATE = "2019-01-01"
END_DATE = "2026-10-01"
MIN_DAYS_SHARE = 0.5  # Almeno il 50% dei giorni del mese

# Risolve automaticamente la cartella IT/ sia lanciando da IT/src/ sia dalla root
SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR.parent / "raw_data").exists():
    COUNTRY_DIR = SCRIPT_DIR.parent
elif (Path.cwd() / "raw_data").exists():
    COUNTRY_DIR = Path.cwd()
else:
    COUNTRY_DIR = Path.cwd() / "IT"

INPUT_FILE = COUNTRY_DIR / "raw_data" / "incentive_events_IT.csv"
OUTPUT_DIR = COUNTRY_DIR / "interim"

DATE_COLS = ["announced_date", "active_from", "active_to", "application_open_date"]
AMOUNT_COLS = {
    "bev_public_max_eur": "incentive_amount_bev_eur",
    "phev_public_max_eur": "incentive_amount_phev_eur",
    "hev_public_max_eur": "incentive_amount_hev_eur",
}
NO_REGIME = "none"


# ------------------------------------------------------------------------------
# CARICAMENTO E VALIDAZIONE REGIMI
# ------------------------------------------------------------------------------
def load_regimes(path: Path, end_date: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File di input non trovato: {path.resolve()}")

    reg = pd.read_csv(path, parse_dates=DATE_COLS)
    last_day = pd.Timestamp(end_date) + pd.offsets.MonthEnd(0)
    reg["active_to"] = reg["active_to"].fillna(last_day)

    reg = reg.sort_values("active_from").reset_index(drop=True)
    overlap = reg["active_from"].iloc[1:].to_numpy() <= reg["active_to"].iloc[:-1].to_numpy()
    if overlap.any():
        raise ValueError(f"Regimi sovrapposti trovati in {path.name}:\n{reg.loc[1:][overlap]}")
    return reg


# ------------------------------------------------------------------------------
# SERIE 1: INCENTIVE_AMOUNTS (Importo massimo mensile per motorizzazione)
# ------------------------------------------------------------------------------
def build_incentive_amounts(reg: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
    last_day = pd.Timestamp(end_date) + pd.offsets.MonthEnd(0)
    days = pd.date_range(start_date, last_day, freq="D")
    month = days.to_period("M").to_timestamp()

    # Assegna a ogni giorno l'ID del regime in vigore
    daily_regime = pd.Series(NO_REGIME, index=days)
    for _, r in reg.iterrows():
        daily_regime[(days >= r["active_from"]) & (days <= r["active_to"])] = r["regime_id"]

    # Per ogni mese prende il regime prevalente (maggioranza dei giorni del mese)
    monthly_regime = daily_regime.groupby(month).agg(lambda s: s.value_counts().idxmax())

    per_regime = reg.set_index("regime_id")[list(AMOUNT_COLS)].astype(float)
    per_regime.loc[NO_REGIME] = 0.0

    amounts = per_regime.loc[monthly_regime.to_numpy()].set_axis(monthly_regime.index)
    amounts = amounts.rename(columns=AMOUNT_COLS).astype("int64")
    amounts["incentive_regime"] = monthly_regime
    return amounts.rename_axis("date").reset_index()


# ------------------------------------------------------------------------------
# SERIE 2: INCENTIVE_ANNOUNCED (Dummy = 1 se annunciato >= 50% mese e attivo dal mese dopo)
# ------------------------------------------------------------------------------
def build_incentive_announced(reg: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
    months_index = pd.date_range(start_date, end_date, freq="MS")
    dummy_vals = []

    for m_start in months_index:
        m_end = m_start + pd.offsets.MonthEnd(0)
        next_m_start = m_start + pd.offsets.MonthBegin(1)
        m_days = pd.date_range(m_start, m_end, freq="D")

        # Considera solo regimi la cui entrata in vigore parte dal mese successivo o più tardi
        future_reg = reg[reg["active_from"] >= next_m_start]

        announced_days = pd.Series(False, index=m_days)
        for _, r in future_reg.iterrows():
            if pd.notna(r["announced_date"]):
                announced_days |= (m_days >= r["announced_date"])

        dummy_vals.append(int(announced_days.mean() >= MIN_DAYS_SHARE))

    return pd.DataFrame({
        "date": months_index,
        "incentive_announced_dummy": pd.Series(dummy_vals, dtype="int64"),
    })


# ------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    regimes = load_regimes(INPUT_FILE, END_DATE)

    df_amounts = build_incentive_amounts(regimes, START_DATE, END_DATE)
    df_announced = build_incentive_announced(regimes, START_DATE, END_DATE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Salvataggio in CSV e Parquet
    df_amounts.to_csv(OUTPUT_DIR / "italy_incentive_amounts.csv", index=False)
    df_amounts.to_parquet(OUTPUT_DIR / "italy_incentive_amounts.parquet", index=False)

    df_announced.to_csv(OUTPUT_DIR / "italy_incentive_announced.csv", index=False)
    df_announced.to_parquet(OUTPUT_DIR / "italy_incentive_announced.parquet", index=False)

    print(f"Input letto da: {INPUT_FILE}")
    print(f"File salvati in: {OUTPUT_DIR}\n")

    summary = df_amounts.merge(df_announced, on="date")
    print("Anteprima righe con incentivi attivi o annunciati:")
    print(summary[(summary["incentive_regime"] != "none") | (summary["incentive_announced_dummy"] == 1)].head(15).to_string(index=False))