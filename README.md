# Forecasting electric and hybrid car shares in Italy and Germany

Web & Data Science project. We forecast, one month ahead, the share of
**battery-electric (BEV)**, **plug-in hybrid (PHEV)** and **hybrid (HEV)** cars in
new car registrations in **Italy** and **Germany**, and test whether running
costs, charging infrastructure and purchase incentives improve the forecast
beyond the history of the share itself.

**Interactive results:** https://albertospezzapria.github.io/web-ds_ev-project/

## Approach

- **Data:** monthly series 2019-01 → 2026-10 per country: the three shares,
  the cost per 100 km of petrol, diesel and electric cars, public charging
  points per 100,000 inhabitants, and the public purchase grant (amount and
  "announced but not yet active") per car type. Both countries are built with
  the same rules and give model datasets with the same 45 columns.
- **Preparation:** each series is made stationary (ADF + KPSS, at most one
  difference for the targets) and enters the models with lags of 1–3 months.
- **Models**, each fitted again at every month (rolling origin, expanding
  window, 52 forecasts per target, 2022-07 → 2026-10):
  - seasonal naive (the value of 12 months earlier): the reference;
  - Elastic Net;
  - LightGBM;
  - Mistral 7B, a local LLM run with Ollama, given an anonymised table of the series.
- **Configurations:** `A` = history of the share + calendar;
  `B` = A + all exogenous features; `A+X` / `B−X` add or remove one feature
  at a time.
- **Evaluation:** MAE, RMSE, MASE; Diebold–Mariano against the seasonal naive;
  R²_OOS against a random walk with drift, tested with Clark–West;
  Benjamini–Hochberg correction for the feature tests.

## Repository layout

```
DE/, IT/                   one folder per country, same structure
  raw_data/                official source files (as downloaded)
  src/                     numbered scripts: raw data → model dataset
  interim/                 one cleaned monthly table per source
  processed/               model dataset, stationary series, stationarity report
    pretests/              cross-correlation, Granger, VIF, noise of each series
  results/                 forecasts, metrics, tests, feature selection, importances
    figures/               charts for the report
    cache/                 cached Mistral answers
common/
  src/build_incentives.py  incentive table from an events file (used for DE)
  src/complete_processed.py  completes IT/processed for the shared scripts
  src/feature_pretests.py  pre-training tests
  src/models/              evaluation framework + one script per model
  src/report/plots.py      report charts
  templates/               empty incentive events table
docs/                      interactive website (GitHub Pages), see docs/README.md
```

## Data sources

| Series | Germany | Italy |
|---|---|---|
| Registrations by drivetrain | Ember | Ember |
| Petrol and diesel prices | EU Weekly Oil Bulletin | EU Weekly Oil Bulletin |
| Electricity price | Eurostat (`nrg_pc_204`, HICP `prc_hicp_minr`) | ISTAT, Eurostat |
| Population | Eurostat (`demo_pjan`) | ISTAT |
| Public charging points | Bundesnetzagentur | IEA (2018–2019), EAFO (2020–2026) |
| Purchase incentives | `DE/raw_data/incentives/incentive_events_DE.csv`, each regime with its official source | `IT/raw_data/incentive_events_IT.csv`, each regime with its legal reference |

The German charging point register (~58 MB) is not versioned: 
`DE/src/05_extraction_charging_points.py` downloads it from the
Bundesnetzagentur on its first run. All other raw files are in the repository.

## Reproduce

Requires Python 3.14 (tested). From the repository root:

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

**1. Datasets** (already in the repository; run again only to rebuild them):

```bash
for f in IT/src/0*.py; do .venv/bin/python "$f"; done
.venv/bin/python common/src/complete_processed.py --country IT
.venv/bin/python common/src/build_incentives.py --country DE
for f in DE/src/0*.py; do .venv/bin/python "$f"; done
```

**2. Tests, models and charts**, for each country (`DE`, `IT`):

```bash
for c in DE IT; do
  .venv/bin/python common/src/feature_pretests.py --country $c
  .venv/bin/python common/src/models/baselines.py --country $c
  .venv/bin/python common/src/models/elasticnet_model.py --country $c
  .venv/bin/python common/src/models/lightgbm_model.py --country $c
  .venv/bin/python common/src/models/mistral_model.py --country $c
  .venv/bin/python common/src/report/plots.py --country $c
done
```

The seasonal naive must run before the other models: it is the reference of
their MASE and tests. Elastic Net takes about 2 minutes per country; the other
steps take seconds.

**Mistral:** the answers are cached in `<country>/results/cache/`, so the
results are reproduced exactly without Ollama. Only new prompts need
[Ollama](https://ollama.com) running locally with `ollama pull mistral:7b`
(temperature 0, fixed seed).

**3. Website data:**

```bash
.venv/bin/python docs/scripts/export_data.py
```

## Main results

Elastic Net and LightGBM beat the seasonal naive on every target (MASE 0.26–0.82), mostly
because they start from the last observed value and the recent trend.
Against a random walk with drift, only a few cases show a significant gain
(R²_OOS up to +0.18 for the German BEV share). No exogenous feature passes the
multiple-testing correction; the clearest single improvement is LightGBM with
all features on the Italian HEV share. Details per model, target and feature
are on the website.
