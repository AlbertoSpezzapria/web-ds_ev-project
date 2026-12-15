"""Export the results of both countries into one JSON file read by the website (docs/).

Usage (from the repository root, after the pipelines and the four models have run):
    .venv/bin/python docs/scripts/export_data.py

INPUT   <CC>/processed/<prefix>_features_levels.csv     shares and drivers in levels
        <CC>/raw_data/**/incentive_events_<CC>.csv       incentive regimes
        <CC>/processed/<prefix>_stationarity_report.csv  ADF / KPSS results
        <CC>/processed/pretests/<prefix>_pretests_summary.csv
        <CC>/results/{forecasts,metrics,rolling,selection,importance,coefficients}_*.csv
        <CC>/results/mistral_answers.csv
OUTPUT  docs/data/site_data.js   (window.SITE_DATA = {...}: a script, not JSON, so the
                                   page also works when opened from disk, without a server)

Only the main configs (A, B; "none" for the baseline) are exported for the
forecasts; the metrics of the A+X / B-X configs are kept for the feature section.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs" / "data" / "site_data.js"
COUNTRIES = {"DE": "germany", "IT": "italy"}
MODELS = ["baselines", "elasticnet", "lightgbm", "mistral"]
MAIN_CONFIGS = ["none", "A", "B"]
TARGETS = ["bev_share", "phev_share", "hev_share"]


def records(df: pd.DataFrame, digits: int = 4) -> list[dict]:
    """DataFrame -> list of dicts, rounded, NaN -> None, dates -> YYYY-MM."""
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].dt.strftime("%Y-%m")
        elif pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].round(digits)
    df = df.astype(object).where(pd.notna(df), None)
    return df.to_dict(orient="records")


def read(path: Path, dates=()) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in dates:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    return df


def concat_results(country: str, kind: str, dates=()) -> pd.DataFrame:
    frames = []
    for model in MODELS:
        path = REPO / country / "results" / f"{kind}_{model}.csv"
        if path.exists():
            frames.append(read(path, dates))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def example_prompt(country: str) -> dict:
    """The Mistral prompt (config A) for the first origin, BEV, shortened for display."""
    sys.path.insert(0, str(REPO / "common" / "src" / "models"))
    from mistral_model import build_prompt, rescale  # noqa: E402  (pure functions, no server call)

    levels = read(REPO / country / "processed" / f"{COUNTRIES[country]}_features_levels.csv", ["date"])
    y = levels.set_index("date")["bev_share"]
    origin = pd.Timestamp("2022-06-01")
    y_in, _ = rescale(y[y.index <= origin])
    prompt = build_prompt(y_in, None, origin + pd.DateOffset(months=1))
    lines = prompt.split("\n")
    head_end = lines.index("t\tmonth\ty") + 1
    rows = lines[head_end:]
    table_end = next(i for i, line in enumerate(rows) if line == "")
    shown = lines[:head_end] + rows[:4] + ["…"] + rows[table_end - 3:table_end] + rows[table_end:]
    return {"country": country, "target": "bev_share", "origin": "2022-06", "text": "\n".join(shown)}


def export_country(country: str) -> dict:
    prefix = COUNTRIES[country]
    base = REPO / country
    out = {}

    levels = read(base / "processed" / f"{prefix}_features_levels.csv", ["date"])
    out["levels"] = records(levels, 3)

    events_path = next(base.joinpath("raw_data").rglob(f"incentive_events_{country}.csv"))
    events = pd.read_csv(events_path)
    keep = ["regime_id", "name", "change_type", "eligible_buyers", "announced_date", "active_from",
            "active_to", "bev_public_max_eur", "phev_public_max_eur", "hev_public_max_eur", "source_1"]
    out["incentives"] = records(events[keep])

    out["stationarity"] = records(read(base / "processed" / f"{prefix}_stationarity_report.csv"))
    out["pretests"] = records(read(base / "processed" / "pretests" / f"{prefix}_pretests_summary.csv"))

    fc = concat_results(country, "forecasts", ["origin", "date"])
    fc = fc[fc["config"].isin(MAIN_CONFIGS)]
    out["forecasts"] = records(fc[["target", "model", "config", "date", "y_true", "y_pred", "error"]], 3)

    out["metrics"] = records(concat_results(country, "metrics"))
    rolling = concat_results(country, "rolling", ["date"])
    out["rolling"] = records(rolling[["target", "model", "config", "date", "rolling_rmse"]], 3)
    out["selection"] = records(concat_results(country, "selection"))

    imp = read(base / "results" / "importance_lightgbm.csv")
    out["importance"] = records(imp)
    coef = read(base / "results" / "coefficients_elasticnet.csv")
    out["coefficients"] = records(coef)

    ans = read(base / "results" / "mistral_answers.csv", ["origin"])
    ans["fallback"] = ans["fallback"].astype(str).str.lower() == "true"
    out["mistral_fallback"] = records(
        ans.groupby(["target", "config"])["fallback"].agg(["sum", "count"]).reset_index()
        .rename(columns={"sum": "fallback", "count": "calls"}))
    ans["date"] = ans["origin"] + pd.DateOffset(months=1)
    out["mistral_answers"] = records(ans[["target", "config", "date", "answer", "fallback"]])
    return out


def main() -> None:
    data = {"meta": {"first_month": None, "last_month": None, "first_forecast": None},
            "countries": {}}
    for country in COUNTRIES:
        data["countries"][country] = export_country(country)
    lv = data["countries"]["DE"]["levels"]
    fc = data["countries"]["DE"]["forecasts"]
    data["meta"] = {"first_month": lv[0]["date"], "last_month": lv[-1]["date"],
                    "first_forecast": min(r["date"] for r in fc),
                    "n_forecasts": len({r["date"] for r in fc})}
    data["prompt_example"] = example_prompt("DE")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("window.SITE_DATA = " + json.dumps(data, separators=(",", ":"), default=lambda o: o.item()
                              if isinstance(o, np.generic) else str(o)) + ";\n")
    print(f"wrote {OUT.relative_to(REPO)} ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
