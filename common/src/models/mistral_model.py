"""LLM model (L4): Mistral 7B run locally, models A (history only) and B (all features), for any country.

Shared by all countries. Usage (from the repository root), after baselines.py,
with the Ollama server running (`ollama serve`) and the model downloaded
(`ollama pull mistral:7b`):
    .venv/bin/python common/src/models/mistral_model.py --country DE
    .venv/bin/python common/src/models/mistral_model.py --country DE --limit 3   # quick test: 3 origins

HOW IT WORKS (LLMTime approach, Gruver et al. 2023)
    The language model is not trained: the past values are written in the
    prompt as a table of numbers, and the model is asked to continue the
    series by one month. It sees the data up to the origin T only.
    - Temperature 0 and a fixed seed: the same prompt always gets the same
      answer, so the results can be reproduced.
    - JSON answer {"forecast": <number>}: no free text to interpret.
    - Every answer is cached: a run that stops can restart without repeating
      the calls, and a second run gives exactly the same results.

ANONYMISED PROMPT (against memorisation)
    Mistral was trained on web text that may contain the real shares (news,
    official statistics). If it recognised "Germany, BEV, January 2023" it could
    remember the value instead of forecasting it. So the prompt contains no
    country, no real names and no years: the months are t = 1, 2, ... with
    the month of the year only (for seasonality), the features are called
    x1, x2, ..., and every continuous series is rescaled (see rescale).

LEVELS, NOT DIFFERENCES
    Unlike the trees, an LLM can extrapolate a trend, and a table of
    differences (noise around 0) shows it almost nothing. So the prompt holds
    the series in levels; the forecast is turned back to a share in percent
    and scored like every other model (evaluation.py).

INPUT
    <CC>/interim/**/<prefix>_ev_monthly.parquet   the shares in levels
    <CC>/processed/<prefix>_dataset.parquet       the features in levels (config B)

FEATURE SETS (config), the same information as the LightGBM configs
    A   the target series + month of the year
    B   A + running costs (petrol, diesel, EV per 100 km), charging points
        per 100k inhabitants, the three 0/1 incentive dummies and the
        announced dummy, all up to month T

OUTPUTS (<CC>/results/)
    forecasts_mistral.(parquet|csv), metrics_mistral.csv, tests_mistral.csv
    mistral_answers.csv     raw answer of every call and whether it was parsed;
                            an answer that cannot be read is replaced by the
                            last value (naive) and marked fallback = True
    cache/mistral_cache.json   answers by prompt (not needed to read the results)
"""
import argparse
import hashlib
import json
import re
import urllib.request

import numpy as np
import pandas as pd

from evaluation import (FILE_PREFIX, HORIZON, REPO_DIR, TARGETS, load_shares, origins,
                        save_results)

MODEL_NAME = "mistral"
OLLAMA_URL = "http://localhost:11434/api/generate"
LLM = "mistral:7b"
OPTIONS = {
    "temperature": 0,     # always the most likely answer
    "seed": 42,
    "num_ctx": 8192,      # context window: the longest prompt (config B) is about 3000 tokens
    "num_predict": 50,    # the answer is one short JSON object
}

# Features of config B, in levels. Continuous ones are rescaled; the dummies
# are built from the incentive amounts (1 if a public grant is in force).
CONTINUOUS = ["cost_petrol_100km", "cost_diesel_100km", "cost_ev_100km", "charging_points_per_100k"]
DUMMIES = {
    "incentive_bev_dummy": "incentive_amount_bev_eur",
    "incentive_phev_dummy": "incentive_amount_phev_eur",
    "incentive_hev_dummy": "incentive_amount_hev_eur",
}
ANNOUNCED = "incentive_announced_dummy"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ------------------------------------------------------------------------------
# DATA
# ------------------------------------------------------------------------------
def load_features(country: str) -> pd.DataFrame:
    """Features of config B in levels, indexed by date (x1, x2, ... in this order)."""
    path = REPO_DIR / country / "processed" / f"{FILE_PREFIX[country]}_dataset.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run the country's dataset script first")
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    for dummy, amount in DUMMIES.items():
        df[dummy] = (df[amount] > 0).astype(int)
    return df[CONTINUOUS + list(DUMMIES) + [ANNOUNCED]]


def rescale(series: pd.Series) -> tuple[pd.Series, float]:
    """Divide by a constant so that the largest absolute value of the history is 10.

    Hides the real values (against memorisation) and puts every series on the
    same range. Returns the scaled series and the constant, to scale back.
    """
    scale = series.abs().max() / 10
    return series / scale, scale


# ------------------------------------------------------------------------------
# PROMPT
# ------------------------------------------------------------------------------
def build_prompt(y: pd.Series, x: pd.DataFrame | None, next_date: pd.Timestamp) -> str:
    """Prompt for one forecast. y and x hold the months up to the origin only, already rescaled."""
    t_next = len(y) + 1
    lines = ["You are an expert forecaster of monthly time series.",
             "Values are rescaled; the month of the year is given for seasonality."]
    if x is None:
        lines.append("y = the series to forecast.\n")
        lines.append("t\tmonth\ty")
        for t, (date, value) in enumerate(y.items(), start=1):
            lines.append(f"{t}\t{MONTHS[date.month - 1]}\t{value:.2f}")
    else:
        n_cont = len(CONTINUOUS)
        names = [f"x{i}" for i in range(1, x.shape[1] + 1)]
        lines.append(f"y = the series to forecast; x1..x{n_cont} = related monthly indicators; "
                     f"x{n_cont + 1}..x{x.shape[1]} = 0/1 policy indicators.\n")
        lines.append("t\tmonth\ty\t" + "\t".join(names))
        for t, (date, value) in enumerate(y.items(), start=1):
            row = x.loc[date]
            cells = [f"{row.iloc[i]:.2f}" for i in range(n_cont)] + \
                    [f"{int(row.iloc[i])}" for i in range(n_cont, x.shape[1])]
            lines.append(f"{t}\t{MONTHS[date.month - 1]}\t{value:.2f}\t" + "\t".join(cells))
    lines.append(f"\nForecast y at t={t_next} ({MONTHS[next_date.month - 1]}).")
    lines.append('Answer only with JSON: {"forecast": <number>}')
    return "\n".join(lines)


# ------------------------------------------------------------------------------
# CALLS (with cache)
# ------------------------------------------------------------------------------
def ask(prompt: str, cache: dict) -> str:
    """Raw answer of the model to a prompt; from the cache if already asked."""
    key = hashlib.sha256(json.dumps([LLM, OPTIONS, prompt]).encode()).hexdigest()
    if key not in cache:
        body = json.dumps({"model": LLM, "prompt": prompt, "stream": False,
                           "format": "json", "options": OPTIONS}).encode()
        request = urllib.request.Request(OLLAMA_URL, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=300) as response:
            cache[key] = json.load(response)["response"]
    return cache[key]


def parse(answer: str) -> float | None:
    """The number in {"forecast": <number>}, or None if the answer cannot be read."""
    try:
        value = float(json.loads(answer)["forecast"])
    except (ValueError, KeyError, TypeError):
        # Fallback: a number written right after "forecast".
        match = re.search(r'"forecast"\s*:\s*"?(-?\d+(?:\.\d+)?)', answer)
        value = float(match.group(1)) if match else None
    return value if value is not None and np.isfinite(value) else None


# ------------------------------------------------------------------------------
# ROLLING-ORIGIN FORECASTS
# ------------------------------------------------------------------------------
def forecast_all(shares: pd.DataFrame, features: pd.DataFrame, country: str,
                 cache: dict, limit: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One call per target x config x origin; return forecasts and raw answers."""
    rows, answers = [], []
    for target in TARGETS:
        series = shares[target].dropna()
        for origin in origins(series.index, HORIZON)[:limit]:
            date = origin + pd.DateOffset(months=HORIZON)
            history = series[series.index <= origin]  # no look-ahead
            y, y_scale = rescale(history)
            # Each feature is rescaled on its own history; dummies stay 0/1.
            x = features.loc[history.index].copy()
            for col in CONTINUOUS:
                x[col] = rescale(x[col])[0]

            for config, x_in in [("A", None), ("B", x)]:
                answer = ask(build_prompt(y, x_in, date), cache)
                value = parse(answer)
                fallback = value is None
                y_pred = history.iloc[-1] if fallback else value * y_scale
                y_true = series.loc[date]
                rows.append({
                    "country": country, "target": target, "model": MODEL_NAME, "config": config,
                    "origin": origin, "date": date, "horizon": HORIZON,
                    "y_true": y_true, "y_pred": y_pred, "error": y_pred - y_true,
                })
                answers.append({"target": target, "config": config, "origin": origin,
                                "answer": answer.strip(), "fallback": fallback})
        print(f"  {target}: done")
    return pd.DataFrame(rows), pd.DataFrame(answers)


# ------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mistral (local, Ollama) forecasts, configs A and B.")
    parser.add_argument("--country", required=True, choices=sorted(FILE_PREFIX), help="country code, e.g. DE")
    parser.add_argument("--limit", type=int, default=None,
                        help="only the first N origins (quick test; results are not saved)")
    args = parser.parse_args()

    results_dir = REPO_DIR / args.country / "results"
    cache_file = results_dir / "cache" / "mistral_cache.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}

    shares = load_shares(args.country)
    features = load_features(args.country)
    try:
        forecasts, answers = forecast_all(shares, features, args.country, cache, args.limit)
    finally:
        # Save the answers obtained so far, also if the run stops.
        cache_file.write_text(json.dumps(cache))

    print(f"{args.country}: {len(forecasts)} forecasts, {answers['fallback'].sum()} answers not readable")
    if args.limit:
        print(forecasts[["target", "config", "date", "y_true", "y_pred", "error"]].round({"y_true": 2, "y_pred": 2, "error": 2}).to_string(index=False))
    else:
        metrics = save_results(forecasts, args.country, MODEL_NAME)
        answers.to_csv(results_dir / f"{MODEL_NAME}_answers.csv", index=False)
        print(metrics.round(3).to_string(index=False))
