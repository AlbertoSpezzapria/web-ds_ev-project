"""Charts for the report, from the files in <CC>/results/ and <CC>/processed/pretests/.

Shared by all countries. Usage (from the repository root), after the models:
    .venv/bin/python common/src/report/plots.py --country DE

OUTPUTS (<CC>/results/figures/, PNG)
    rolling_rmse.png        RMSE over the last 6 forecasts, one panel per target,
                            every model's main configs + the seasonal naive, with the
                            months where an incentive amount changes: WHEN do the
                            models miss?
    forecasts.png           share observed vs forecast (seasonal naive, LightGBM A,
                            Elastic Net A, Mistral A), one panel per target
    noise.png               std / sigma_mad of every stationary series: ~1 steady
                            noise, > 1.5 variance from a few spikes
    importance_lightgbm.png share of the gain of the top features of LightGBM B,
                            mean +- std over the 52 fits (stability)

Colors: fixed order per model/config (the same series has the same color in
every chart); the seasonal naive, the reference, is a dashed gray line.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models"))
from evaluation import FILE_PREFIX, REPO_DIR, TARGETS  # noqa: E402

# ------------------------------------------------------------------------------
# STYLE
# ------------------------------------------------------------------------------
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
REFERENCE = "#8a8a8a"   # seasonal naive
SERIES = {               # fixed categorical order, never by rank
    ("lightgbm", "A"): ("LightGBM A", "#257de0"),
    ("lightgbm", "B"): ("LightGBM B", "#f47230"),
    ("mistral", "A"): ("Mistral A", "#00b894"),
    ("mistral", "B"): ("Mistral B", "#f2a600"),
    ("elasticnet", "A"): ("Elastic Net A", "#ee7fac"),
    ("elasticnet", "B"): ("Elastic Net B", "#6a4ce2"),
}
TITLES = {"bev_share": "BEV", "phev_share": "PHEV", "hev_share": "HEV"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


# ------------------------------------------------------------------------------
# DATA
# ------------------------------------------------------------------------------
def read_results(country: str, kind: str) -> pd.DataFrame:
    """All <kind>_<model>.parquet/csv files of the country, stacked."""
    folder = REPO_DIR / country / "results"
    parts = []
    for path in sorted(folder.glob(f"{kind}_*.csv")):
        parquet = path.with_suffix(".parquet")
        parts.append(pd.read_parquet(parquet) if parquet.exists() else pd.read_csv(path))
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


def incentive_events(country: str, start: pd.Timestamp, end: pd.Timestamp) -> list[tuple]:
    """Months where an incentive amount goes up (+) or down (−), inside [start, end]: (date, label)."""
    path = REPO_DIR / country / "processed" / f"{FILE_PREFIX[country]}_features_levels.parquet"
    levels = pd.read_parquet(path)
    levels["date"] = pd.to_datetime(levels["date"])
    levels = levels.set_index("date").sort_index()
    events = {}
    for col in [c for c in levels.columns if c.startswith("incentive_amount_")]:
        step = levels[col].diff().fillna(0)
        for date in levels.index[step != 0]:
            if start <= date <= end:
                name = col.removeprefix("incentive_amount_")
                events.setdefault(date, []).append(f"{name}{'+' if step[date] > 0 else '−'}")
    return [(d, " ".join(labels)) for d, labels in sorted(events.items())]


def mark_events(ax, events: list[tuple], label: bool) -> None:
    """Vertical dotted lines at the incentive changes, labelled on the top panel only."""
    for date, text in events:
        ax.axvline(date, color=TEXT_2, linestyle=":", linewidth=1, zorder=0)
        if label:
            ax.annotate(text, (date, 1), xycoords=("data", "axes fraction"), xytext=(-2, -3),
                        textcoords="offset points", fontsize=7, color=TEXT_2, va="top",
                        ha="right", rotation=90)


# ------------------------------------------------------------------------------
# CHARTS
# ------------------------------------------------------------------------------
def plot_rolling(country: str, out: Path) -> None:
    rolling = read_results(country, "rolling")
    events = incentive_events(country, rolling["date"].min(), rolling["date"].max())
    fig, axes = plt.subplots(len(TARGETS), 1, figsize=(8, 7.5), sharex=True)
    for i, (ax, target) in enumerate(zip(axes, TARGETS)):
        g = rolling[rolling["target"] == target]
        ref = g[g["model"] == "seasonal_naive"]
        ax.plot(ref["date"], ref["rolling_rmse"], color=REFERENCE, linestyle="--", linewidth=2,
                label="Seasonal naive")
        for (model, config), (name, color) in SERIES.items():
            s = g[(g["model"] == model) & (g["config"] == config)]
            if len(s):
                ax.plot(s["date"], s["rolling_rmse"], color=color, linewidth=2, label=name)
        mark_events(ax, events, label=i == 0)
        ax.set_title(TITLES[target], loc="left")
        ax.set_ylabel("6-month RMSE (p.p.)")
        ax.set_ylim(bottom=0)
    axes[0].legend(ncol=5, loc="lower left", bbox_to_anchor=(0, 1.08), fontsize=8)
    axes[-1].set_xlabel("Last month of the window")
    fig.suptitle(f"{country}: error over a rolling 6-month window", x=0.01, ha="left",
                 fontweight="bold", y=1.0)
    fig.savefig(out / "rolling_rmse.png")
    plt.close(fig)


def plot_forecasts(country: str, out: Path) -> None:
    fc = read_results(country, "forecasts")
    events = incentive_events(country, fc["date"].min(), fc["date"].max())
    fig, axes = plt.subplots(len(TARGETS), 1, figsize=(8, 7.5), sharex=True)
    for i, (ax, target) in enumerate(zip(axes, TARGETS)):
        g = fc[fc["target"] == target]
        actual = g.drop_duplicates("date").sort_values("date")
        ax.plot(actual["date"], actual["y_true"], color=TEXT, linewidth=2, label="Observed")
        ref = g[g["model"] == "seasonal_naive"]
        ax.plot(ref["date"], ref["y_pred"], color=REFERENCE, linestyle="--", linewidth=1.5,
                label="Seasonal naive")
        for key in [("lightgbm", "A"), ("elasticnet", "A"), ("mistral", "A")]:
            s = g[(g["model"] == key[0]) & (g["config"] == key[1])]
            if len(s):
                name, color = SERIES[key]
                ax.plot(s["date"], s["y_pred"], color=color, linewidth=1.5, label=name)
        mark_events(ax, events, label=i == 0)
        ax.set_title(TITLES[target], loc="left")
        ax.set_ylabel("Share (%)")
    axes[0].legend(ncol=5, loc="lower left", bbox_to_anchor=(0, 1.08), fontsize=8)
    axes[-1].set_xlabel("Forecast month (one month ahead)")
    fig.suptitle(f"{country}: observed share and forecasts", x=0.01, ha="left",
                 fontweight="bold", y=1.0)
    fig.savefig(out / "forecasts.png")
    plt.close(fig)


def plot_noise(country: str, out: Path) -> None:
    path = REPO_DIR / country / "processed" / "pretests" / f"{FILE_PREFIX[country]}_noise.csv"
    noise = pd.read_csv(path).sort_values("std_mad")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(noise["series"], noise["std_mad"], color="#257de0", height=0.6)
    for y, (v, peak) in enumerate(zip(noise["std_mad"], noise["peak_date"])):
        ax.annotate(f"{v:.1f}  (peak {peak})", (v, y), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT)
    ax.axvline(1, color=TEXT_2, linewidth=1)
    ax.axvline(1.5, color=TEXT_2, linewidth=1, linestyle=":")
    ax.set_xlim(0, noise["std_mad"].max() * 1.35)
    ax.set_xlabel("σ / σ_MAD  (1 = steady noise, > 1.5 = variance from a few spikes)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"{country}: noise of the stationary series (all months)", loc="left")
    fig.savefig(out / "noise.png")
    plt.close(fig)


def plot_importance(country: str, out: Path, top: int = 6) -> None:
    path = REPO_DIR / country / "results" / "importance_lightgbm.csv"
    if not path.exists():
        return
    imp = pd.read_csv(path).query("config == 'B'")
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(11, 3.4))
    for ax, target in zip(axes, TARGETS):
        g = imp[imp["target"] == target].nlargest(top, "gain_share").iloc[::-1]
        ax.barh(g["feature"], g["gain_share"] * 100, xerr=g["gain_std"] * 100, color="#257de0",
                height=0.6, error_kw={"ecolor": TEXT_2, "elinewidth": 1, "capsize": 2})
        ax.set_title(TITLES[target], loc="left")
        ax.set_xlabel("Share of the gain (%), mean ± std")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle(f"{country}: most used features of LightGBM B over the 52 fits",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "importance_lightgbm.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Charts for the report.")
    parser.add_argument("--country", required=True, choices=sorted(FILE_PREFIX), help="country code, e.g. DE")
    args = parser.parse_args()

    out_dir = REPO_DIR / args.country / "results" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_rolling(args.country, out_dir)
    plot_forecasts(args.country, out_dir)
    plot_noise(args.country, out_dir)
    plot_importance(args.country, out_dir)
    print(f"Charts written to {out_dir.relative_to(REPO_DIR)}")
