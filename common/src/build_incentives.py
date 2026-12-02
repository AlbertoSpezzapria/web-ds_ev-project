"""Monthly incentive features for one country, built from a hand-curated table of regimes.

Shared by all countries. Usage (from the repository root):
    .venv/bin/python common/src/build_incentives.py --country DE
    .venv/bin/python common/src/build_incentives.py --country IT
    .venv/bin/python common/src/build_incentives.py --country DE --end 2026-12-01

INPUT
    <CC>/raw_data/incentives/incentive_events_<CC>.csv   (CC = DE, IT, ...)
    The empty template is common/templates/incentive_events_TEMPLATE.csv.
    One row per REGIME: a period in which the rules of the incentive stay the
    same. The rows follow each other in time and must not overlap. The change
    of rules (raised, cut, stopped, ...) is the boundary between two rows.
    Dates of each row:
        announced_date         first official announcement of this regime
        active_from, active_to registration dates the regime applies to (both
                               inclusive). active_to empty = still in force.
        application_open_date  when buyers could actually apply (later than
                               active_from = retroactive incentive)
    Amounts per car: <type>_public_max_eur, type = bev, phev, hev. Only the
    maximum PUBLIC grant: any mandatory manufacturer discount is written in
    the notes, not used as a feature.
    change_type, eligible_buyers, notes and sources are documentation only.

DESIGN CHOICE (decided with the project partner)
    The features follow mechanical rules based only on official dates and
    amounts. Nothing is built on the effect we expect (e.g. "buyers wait" or
    "buyers buy earlier"): the model has to estimate it from the data.
    For this reason change_type is NOT used to build the features.

OUTPUTS (<CC>/interim/, prefix = germany, italy, ...)
1. <prefix>_incentive_amount.(parquet|csv)
       incentive_amount_bev_eur    max public grant for a BEV
                                   (called incentive_amount_eur in the PDF)
       incentive_amount_phev_eur   max public grant for a PHEV
       incentive_amount_hev_eur    max public grant for a HEV (0 if not eligible)
       incentive_regime            id of the regime (label, not a feature)
   Each month takes the regime in force for most of its days and its full
   amounts (0 if no regime): there are no partial values. Example: in Dec 2023
   the bonus was open for 17 days of 31, so the month gets the full 4500 EUR.

2. <prefix>_incentive_dummy.(parquet|csv)
       incentive_announced_dummy   1 while a change of rules (of any kind) is
                                   officially announced but does not apply yet,
                                   i.e. from announced_date to active_from.
   A month is 1 when this window covers at least half of its days.

3. <prefix>_incentive_lags.csv (reference only, not a feature table)
   One row per regime with the days from the announcement to the activation
   and to the opening of the applications, and whether it was retroactive.
"""
import argparse
from pathlib import Path

import pandas as pd

# ------------------------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------------------------
START_DATE = "2019-01-01"   # first month (same window as the other tables)
END_DATE = "2026-11-01"     # default last month; can be changed with --end
MIN_DAYS_SHARE = 0.5        # share of a month's days needed to count the month
                            # (for the regime of the month and for the dummy)

REPO_DIR = Path(__file__).resolve().parent.parent.parent  # repository root

# Country code -> prefix of the output files (as in the other interim tables).
FILE_PREFIX = {"DE": "germany", "IT": "italy", "FR": "france", "ES": "spain"}

DATE_COLS = ["announced_date", "active_from", "active_to", "application_open_date"]

# Amount column in the regimes table -> column name in the monthly output.
AMOUNT_COLS = {
    "bev_public_max_eur": "incentive_amount_bev_eur",
    "phev_public_max_eur": "incentive_amount_phev_eur",
    "hev_public_max_eur": "incentive_amount_hev_eur",
}

NO_REGIME = "none"  # label of the days not covered by any regime


# ------------------------------------------------------------------------------
# READING THE REGIMES TABLE
# ------------------------------------------------------------------------------
def load_regimes(path: Path, end_date: str) -> pd.DataFrame:
    """Read the regimes table, close the regime still in force and check overlaps."""
    reg = pd.read_csv(path, parse_dates=DATE_COLS)

    # A regime still in force (empty active_to) lasts until the end of the
    # study window, i.e. the last day of the last month.
    last_day = pd.Timestamp(end_date) + pd.offsets.MonthEnd(0)
    reg["active_to"] = reg["active_to"].fillna(last_day)

    # Two regimes active on the same day would give two different amounts.
    # After sorting by start date, each regime must start after the previous
    # one has ended.
    reg = reg.sort_values("active_from").reset_index(drop=True)
    overlap = reg["active_from"].iloc[1:].to_numpy() <= reg["active_to"].iloc[:-1].to_numpy()
    if overlap.any():
        raise ValueError(f"Overlapping regimes in {path.name}:\n{reg.loc[1:][overlap]}")
    return reg


# ------------------------------------------------------------------------------
# DAILY HELPERS
# Everything is computed day by day first and then summarised per month,
# because regimes and announcements often start in the middle of a month.
# ------------------------------------------------------------------------------
def regime_per_day(reg: pd.DataFrame, days: pd.DatetimeIndex) -> pd.Series:
    """For each day, the id of the regime in force (NO_REGIME if none)."""
    out = pd.Series(NO_REGIME, index=days)
    for _, r in reg.iterrows():
        out[(days >= r["active_from"]) & (days <= r["active_to"])] = r["regime_id"]
    return out


def flag_per_day(days: pd.DatetimeIndex, windows: list[tuple]) -> pd.Series:
    """1 on each day inside at least one [start, end) window, 0 elsewhere.

    Windows with a missing date, or ending on or before their start, are
    skipped: e.g. a retroactive regime that applies from the announcement day.
    """
    out = pd.Series(0, index=days)
    for start, end in windows:
        if pd.notna(start) and pd.notna(end) and end > start:
            out[(days >= start) & (days < end)] = 1
    return out


# ------------------------------------------------------------------------------
# MONTHLY TABLES
# ------------------------------------------------------------------------------
def monthly_amounts(reg: pd.DataFrame, days: pd.DatetimeIndex, month: pd.DatetimeIndex) -> pd.DataFrame:
    """Full amounts of the regime in force for most days of each month."""
    # Most frequent regime id among the days of the month. With
    # MIN_DAYS_SHARE = 0.5 this is the regime covering at least half the month.
    regime = regime_per_day(reg, days).groupby(month).agg(lambda s: s.value_counts().idxmax())

    # Amounts of each regime, plus a row of zeros for the months without one.
    per_regime = reg.set_index("regime_id")[list(AMOUNT_COLS)].astype(float)
    per_regime.loc[NO_REGIME] = 0.0

    # Look up the amounts of each month's regime.
    out = per_regime.loc[regime.to_numpy()].set_axis(regime.index)
    out = out.rename(columns=AMOUNT_COLS).astype("int64")
    out["incentive_regime"] = regime
    return out.rename_axis("date").reset_index()


def monthly_announced_dummy(reg: pd.DataFrame, days: pd.DatetimeIndex, month: pd.DatetimeIndex) -> pd.DataFrame:
    """1 in the months between the announcement and the start of any regime."""
    # Same rule for every regime, whatever the direction of the change.
    flags = flag_per_day(days, list(zip(reg["announced_date"], reg["active_from"])))
    # The monthly mean of a 0/1 daily flag is the share of the month's days
    # covered by a window: the month is 1 if it reaches MIN_DAYS_SHARE.
    out = (flags.groupby(month).mean() >= MIN_DAYS_SHARE).astype("int64")
    return out.rename("incentive_announced_dummy").rename_axis("date").reset_index()


def regime_lags(reg: pd.DataFrame) -> pd.DataFrame:
    """One row per regime with the lags (in days) between its official dates."""
    out = reg[["regime_id", "name", "change_type"] + DATE_COLS].copy()
    out["lag_announce_to_active_days"] = (out["active_from"] - out["announced_date"]).dt.days
    out["lag_announce_to_application_days"] = (out["application_open_date"] - out["announced_date"]).dt.days
    # Retroactive = cars qualified before buyers could apply.
    out["retroactive"] = out["application_open_date"] > out["active_from"]
    return out


def build(regimes_file: Path, end_date: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build the three output tables for one country."""
    reg = load_regimes(regimes_file, end_date)

    # Every day of the study window, and the month (1st day) each day belongs to.
    days = pd.date_range(START_DATE, pd.Timestamp(end_date) + pd.offsets.MonthEnd(0), freq="D")
    month = days.to_period("M").to_timestamp()

    return (
        monthly_amounts(reg, days, month),
        monthly_announced_dummy(reg, days, month),
        regime_lags(reg),
    )


# ------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build monthly incentive features for one country.")
    parser.add_argument("--country", required=True, choices=sorted(FILE_PREFIX), help="country code, e.g. DE")
    parser.add_argument("--end", default=END_DATE, help=f"last month, YYYY-MM-01 (default {END_DATE})")
    args = parser.parse_args()

    regimes_file = REPO_DIR / args.country / "raw_data" / "incentives" / f"incentive_events_{args.country}.csv"
    if not regimes_file.exists():
        raise FileNotFoundError(
            f"{regimes_file} not found: copy common/templates/incentive_events_TEMPLATE.csv there and fill it in")
    interim_dir = REPO_DIR / args.country / "interim"
    interim_dir.mkdir(parents=True, exist_ok=True)
    prefix = FILE_PREFIX[args.country]

    amounts, dummy, lags = build(regimes_file, args.end)

    # Parquet for code, CSV for people and git diffs.
    for table, name in [(amounts, "incentive_amount"), (dummy, "incentive_dummy")]:
        table.to_parquet(interim_dir / f"{prefix}_{name}.parquet", index=False)
        table.to_csv(interim_dir / f"{prefix}_{name}.csv", index=False)
    lags.to_csv(interim_dir / f"{prefix}_incentive_lags.csv", index=False)

    # Quick visual check: the lags of each regime, then only the months in
    # which at least one value changes from the previous month.
    print(lags.drop(columns=["name"]).to_string(index=False))
    both = amounts.merge(dummy, on="date").set_index("date")
    changed = both.ne(both.shift()).any(axis=1)
    print("\nMonths where something changes:")
    print(both[changed].reset_index().to_string(index=False))
