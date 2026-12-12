# Data schema (shared by all countries)

Every country folder (`IT/`, `DE/`, ...) must produce tables with **the same names, columns,
units and definitions** described here. This way the datasets can be stacked into one panel
for the model. Column names follow the Italian pipeline. If you change a column, update this
file in the same commit.

## Conventions

| Topic | Rule |
|---|---|
| Time | One row per calendar month. `date` = first day of the month (`2026-10-01` = October 2026). |
| Window | From `2019-01-01` to the last month covered by **all** sources (inner join in the final dataset). |
| Shares | Percent, 0–100 (not 0–1). |
| Money | EUR, all taxes included. Prices per unit: `_eur_l`, `_eur_kwh`. Costs per 100 km: `_100km`. |
| Stocks | Charging points are measured on the **1st day** of the month. |
| Files | Every table is saved as `.parquet` (read by code, keeps types) **and** `.csv` (for people and git diffs). |
| Names | `<CC>/interim/<country>_<table>.(parquet\|csv)`, for example `DE/interim/germany_fuel_prices.parquet`. Final dataset: `<CC>/processed/<country>_dataset.(parquet\|csv)`. |
| Folders | `<CC>/raw_data/` = downloaded files, never edited by hand (except the incentive events table). `<CC>/interim/` = cleaned monthly tables. `<CC>/processed/` = final dataset. `common/` = shared scripts, templates and this file. |

## Interim tables

### `<country>_ev_monthly`: new car registrations (source: Ember, all countries)

| Column | Unit | Definition |
|---|---|---|
| `date` | date | Month |
| `bev_registrations` | cars | Battery electric cars registered (Ember "Battery electric") |
| `hev_registrations` | cars | Full hybrids that **cannot** be plugged in (HEV, Ember "Hybrid") |
| `phev_registrations` | cars | Plug-in hybrids (PHEV, Ember "Plug-in hybrid") |
| `total_registrations` | cars | All new cars (Ember "All drivetrains") |
| `bev_share` | % | BEV / total. **Target** |
| `phev_share` | % | PHEV / total. **Target** |
| `hev_share` | % | HEV / total. Secondary **target** |

HEVs are not EVs: they must never be added to `phev_*`.

### `<country>_fuel_prices`: pump prices (source: EU Weekly Oil Bulletin, "Prices with taxes")

| Column | Unit | Definition |
|---|---|---|
| `petrol_price_eur_l` | EUR/l | Euro-super 95, monthly mean of the weekly prices |
| `diesel_price_eur_l` | EUR/l | Automotive gas oil, same method |
| `cost_petrol_100km` | EUR | `petrol_price_eur_l × 6.5` |
| `cost_diesel_100km` | EUR | `diesel_price_eur_l × 5.5` |

### `<country>_electricity_prices`: electricity and running costs

The household price is a half-yearly Eurostat price (`nrg_pc_204`, band DC 2,500–4,999 kWh/year,
all taxes), spread over the months with the national consumer price index for electricity:
`price = index × k`, where `k = Eurostat price / half-year mean of the index`.

| Column | Unit | Definition |
|---|---|---|
| `elec_domestic_price_eur_kwh` | EUR/kWh | Household electricity price |
| `elec_public_price_eur_kwh` | EUR/kWh | Public charging price = domestic × `PUBLIC_TO_DOMESTIC_RATIO` (country-specific) |
| `cost_ev_100km` | EUR | BEV: blended price × 18 kWh. Blended price = `HOME_CHARGING_SHARE × domestic + (1 − HOME_CHARGING_SHARE) × public` |
| `cost_phev_100km` | EUR | PHEV: 0.5 × blended × 19 kWh + 0.5 × petrol × 6.0 l (half of the km electric) |
| `cost_hev_100km` | EUR | HEV: petrol × 5.0 l |
| `eurostat_sem_anchor_eur_kwh` | EUR/kWh | Eurostat half-year price used as the anchor. Empty when not yet published (that half-year reuses the last `k`) |
| `petrol_ev_cost_ratio` | ratio | `cost_petrol_100km / cost_ev_100km` (> 1: electric is cheaper) |
| `petrol_phev_cost_ratio` | ratio | `cost_petrol_100km / cost_phev_100km` |
| `petrol_hev_cost_ratio` | ratio | `cost_petrol_100km / cost_hev_100km` |

### `<country>_population`

| Column | Unit | Definition |
|---|---|---|
| `population` | people | Resident population. Months without official data are interpolated linearly between known values, and the latest months are **extrapolated linearly** using the latest trend |
| `source` | text | `ISTAT` / `Eurostat` (official), `Linear_Interpolation`, `Linear_Extrapolation` |

### `<country>_charging_points`: public charging points

| Column | Unit | Definition |
|---|---|---|
| `charging_points_normal` | points | Normal points (AC, ≤ 22 kW) |
| `charging_points_fast` | points | Fast points (> 22 kW, mostly DC) |
| `source` | text | Where the month's value comes from |
| `charging_points_total` | points | normal + fast |
| `is_interpolated` | bool | True if the month is not an official data point |
| `population` | people | From `<country>_population` |
| `charging_points_per_100k` | points | total / population × 100,000 |
| `charging_points_normal_per_100k` | points | normal / population × 100,000 |
| `charging_points_fast_per_100k` | points | fast / population × 100,000 |

Points are counted, not stations: a station with 2 sockets counts as 2.

### `<country>_incentive_amount` / `_incentive_dummy` / `_incentive_lags`

These come from the shared script `common/src/build_incentives.py --country <CC>`. Its input is a
hand-curated table `<CC>/raw_data/incentives/incentive_events_<CC>.csv`, with one row per
regime (a period with constant rules). The empty template is
`common/templates/incentive_events_TEMPLATE.csv`.

Events table:

| Column | Definition |
|---|---|
| `regime_id`, `name` | Short id (`R0`, `R1`, ...) and name |
| `change_type` | `new`, `increase`, `cut`, `end` or `extension` (same rules for a longer period). Documentation only: it is **not** used to build the features, so no direction of the effect is assumed |
| `eligible_buyers` | e.g. `all`, `private`, `private_income_tested` |
| `announced_date` | First official announcement |
| `active_from`, `active_to` | Registration dates the regime applies to, both inclusive. Leave `active_to` empty if the regime is still in force. Regimes must not overlap |
| `application_open_date` | When buyers could actually apply (later than `active_from` = retroactive) |
| `bev_public_max_eur`, `phev_public_max_eur`, `hev_public_max_eur` | Maximum **public** grant per car, by type. 0 where the type is not eligible |
| `notes`, `source_1`, `source_2` | Rules and official sources (URLs). Any mandatory manufacturer/dealer discount is written in `notes` (not a feature) |

Monthly outputs. Each month takes the full amounts of the regime active for most of its days (0 if none), with no partial values. The dummy is 1 when its window covers at least 50% of the month's days. Kept deliberately simple (decided with the partner): mechanical rules from official dates, nothing built on the expected effect.

| Column | Unit | Definition |
|---|---|---|
| `incentive_amount_bev_eur` | EUR | Maximum public grant for a BEV (`incentive_amount_eur` in the PDF, renamed for symmetry with PHEV/HEV) |
| `incentive_amount_phev_eur` | EUR | Maximum public grant for a PHEV |
| `incentive_amount_hev_eur` | EUR | Maximum public grant for a HEV (DE: always 0, the Umweltbonus never covered HEVs) |
| `incentive_regime` | text | Regime in force for most of the month (label only, not a feature) |
| `incentive_announced_dummy` | 0/1 | A change of rules (any type) is officially announced but does not apply yet: from `announced_date` to `active_from` |

`_incentive_lags.csv` has one row per regime with `lag_announce_to_active_days`, `lag_announce_to_application_days` and `retroactive`.

## Final dataset: `<CC>/processed/<country>_dataset`

It is the inner join on `date` of all the interim tables. The bookkeeping columns are removed:
`eurostat_sem_anchor_eur_kwh`, and `source`/`is_interpolated` of the charging points table.
The following columns are added:

| Column | Definition |
|---|---|
| `country` | ISO code (`IT`, `DE`, ...) |
| `elec_price_estimated` | 1 if the month's half-year has no Eurostat price yet |
| `ev_share` | 100 × (BEV + PHEV) / total. Aggregate **target** |
| `diesel_ev_cost_ratio` | `cost_diesel_100km / cost_ev_100km` |
| `petrol_ev_saving_100km`, `diesel_ev_saving_100km` | Cost per 100 km of petrol/diesel minus electric (EUR saved) |
| `charging_points_per_1k_cars` | total points / monthly registrations × 1000 (PDF formula, very seasonal) |
| `charging_points_per_1k_cars_12m` | Same with the registrations of the last 12 months (empty in the first 11 months) |
| `month_sin`, `month_cos` | sin/cos(2π · month / 12) |
| `d_<col>` | Change from the previous month, for: `bev_share`, `phev_share`, `ev_share`, `petrol_price_eur_l`, `diesel_price_eur_l`, `elec_domestic_price_eur_kwh`, `petrol_ev_cost_ratio`, `diesel_ev_cost_ratio`, `incentive_amount_bev_eur`, `charging_points_total` |
| `<col>_lag<k>` | Value k = 1..12 months earlier, for: the three shares, the three prices, `petrol_ev_cost_ratio`, `petrol_phev_cost_ratio`, `diesel_ev_cost_ratio`, the two savings, `incentive_amount_bev_eur`, `incentive_amount_phev_eur`, `incentive_amount_hev_eur` and `incentive_announced_dummy` |

Leakage warning: to predict month t, do not use the same-month registrations or shares, their
`d_`, or `charging_points_per_1k_cars*` (they divide by the same-month registrations). Use the
`_lag` versions.

## Model dataset: `<CC>/processed/<country>_model_dataset`

Only the features used for training, already made stationary and lagged. Built by
`DE/src/07_build_model_dataset.py` (DE) and `IT/src/07_dataset_aggregation.py`, `08_differentiation.py`,
`09_lag.py` (IT); the two datasets have the same 45 columns. For IT,
`common/src/complete_processed.py --country IT` then writes the other processed files the shared
scripts need (features in levels, stationary series, stationarity report).

**Features, in levels before the transformation** (decided with the partner; names as in this
file for every country):

| Group | Columns |
|---|---|
| Targets | `bev_share`, `phev_share`, `hev_share` |
| Running costs per 100 km (EUR) | `cost_petrol_100km`, `cost_diesel_100km`, `cost_ev_100km` (electric car, blended home/public charging price) |
| Infrastructure | `charging_points_per_100k` |
| Incentives, per car type (Italian format, decided with the partner) | `incentive_amount_bev/phev/hev`: highest public grant (EUR) for that type in force on any day of the month; `incentive_announced_bev/phev/hev`: 1 when, for at least half of the month's days, a regime that pays a grant for that type is announced but not in force yet. Both from the events table |
| Calendar | `month_sin`, `month_cos` |

**Stationarity.** Each target, saving and infrastructure series is stationary when ADF rejects a
unit root (p < 0.05) **and** KPSS does not reject stationarity (p ≥ 0.05). If it is not, it is
differenced (t − t−1) and tested again, at most twice; **the targets at most once**. A 2nd
difference of a share over-differences it (DE `bev_share`: the January 2024 break passes for a
unit root, and after diff2 the lag-1 autocorrelation is −0.63) and makes the models extrapolate the
last jump. The report marks a target stopped by this cap with `capped = True`. The tests use
**all the months** (decided with the partner: no hold-out period). The incentive features and the
calendar are not tested and stay as they are. The column name records the transformation:
`<col>_level`, `<col>_diff1`, `<col>_diff2`. Each country writes its choices to
`<country>_stationarity_report.csv`, so the order can differ between countries.

**Lags.** Every feature, incentives included, enters with lags 1, 2 and 3 months
(`<name>_lag1..3`). The transformed targets are also kept at lag 0: they are the values to predict
(y), never inputs. `month_sin` and `month_cos` are kept at lag 0 only. The first rows, where a
difference or a lag is missing, are dropped.

The same series before the lags are saved as `<country>_stationary_series` (input of the
pre-training tests), and the selected features in levels as `<country>_features_levels` (input of
the Mistral prompts).

## Pre-training tests: `<CC>/processed/pretests/`

Shared script `common/src/feature_pretests.py --country <CC>`, run on the stationary series and on
**all the months**. Targets: the three shares. Features: the continuous series; the incentive
features change too rarely and are judged in the models.

| Test | Output | Reading |
|---|---|---|
| Cross-correlation after pre-whitening (AR(p) by AIC on the feature, same filter on the target), lags 1–12 | `<country>_ccf.csv` | target(t) vs feature(t − k); significant outside ±1.96/√n |
| Granger causality, 1–6 lags (F-test) | `<country>_granger.csv` | does the feature's past improve the target's own AR model? |
| Correlation matrix and VIF of the features | `<country>_feature_correlation.csv`, `<country>_vif.csv` | \|r\| > 0.8 or VIF > 10 = near-duplicates |
| Summary | `<country>_pretests_summary.csv` | significant lags, strongest lag, best Granger result, `candidate` |
| Noise of targets and features: classic std vs robust `sigma_mad` = 1.4826 × MAD and `sigma_iqr` = IQR / 1.349; excess kurtosis; month of the largest robust deviation; Ljung–Box at lags 6 and 12 | `<country>_noise.csv` (`series, n, std, sigma_mad, sigma_iqr, std_mad, kurtosis, peak_date, peak_z, ljungbox_p6, ljungbox_p12`) | `std_mad` ≈ 1 steady noise, > 1.5 variance from a few spikes; Ljung–Box p ≥ 0.05 = no autocorrelation to exploit (white noise) |

p-values are corrected with Benjamini–Hochberg within each test. With about 89 months the
tests have low power: they select candidates, the models decide.

## Model results: `<CC>/results/`

Every model script in `common/src/models/` uses the shared framework in `evaluation.py`
(same splits, metrics, tests and output format), so the results of all models and countries can be compared.

**Evaluation design**

| Setting | Value |
|---|---|
| Period | all the months up to `LAST_MONTH = 2026-10` (decided with the partner: no hold-out period, the results above showed little to gain from keeping 12 months aside) |
| Rolling origin, expanding window | for each origin T from 2022-06 to LAST_MONTH − h, the model sees only the data up to T and forecasts T + h (h = 1: 52 forecasts per target, 2022-07 to 2026-10) |
| Scale | every forecast is stored and scored on the **share in levels** (percentage points), also when the model predicts a difference |
| Metrics | MAE, RMSE, MASE = MAE / MAE of the seasonal naive on the same months (< 1 = better than last year's value); shape of the errors (RMSE/MAE, robust σ_MAD, std/σ_MAD); bias; R²_OOS against the random walk with drift; directional accuracy; rolling RMSE over 6 months |
| Error sign | `error = y_pred − y_true`: > 0 = over-forecast (also for `bias`) |
| Tests | Diebold–Mariano with the Harvey–Leybourne–Newbold small-sample correction (non-nested models), on absolute errors (main) and squared errors (check); Clark–West (nested models: A vs A+X, B−X vs B, drift vs model for R²_OOS); both one-sided. Bias: two-sided t-test with Newey–West errors. Direction: one-sided Pesaran–Timmermann |

**Files** (`<model>` = `baselines`, `lightgbm`, `elasticnet`, `mistral`)

| File | Columns |
|---|---|
| `forecasts_<model>.(parquet\|csv)` | `country, target, model, config, origin, date, horizon, y_true, y_pred, error` (one row per forecast; `error = y_pred − y_true`; `config` = feature set, e.g. `A`, `B`, `A+cost_ev_100km`, `B-cost_ev_100km`, `none` for the baselines) |
| `metrics_<model>.csv` | `country, target, model, config, n, mae, rmse, mase, rmse_mae, sigma_mad, std_mad, bias, bias_p, r2_oos, r2_oos_p, da, da_p` (+ `dm_abs_stat, dm_abs_p, dm_stat, dm_p` for every model except the baseline). `rmse_mae` ≈ 1.25 for steady normal errors, > 1.5 = a few big misses dominate; `sigma_mad` = 1.4826 × median \|e − median(e)\| (robust spread); `std_mad` = std / sigma_mad; `bias` = mean error; `r2_oos` = 1 − SSE / SSE of y(T) + mean change up to T (> 0 = signal beyond the trend); `da` = % of months with the direction of y(T+1) − y(T) right. All definitions in `evaluation.compute_metrics` |
| `tests_<model>.csv` | `country, target, model, config, reference, n, dm_abs_stat, dm_abs_p, dm_stat, dm_p`: Diebold–Mariano against the seasonal naive on absolute errors (`dm_abs_*`, main test: consistent with MAE/MASE and robust to the few shock months) and on squared errors (`dm_*`, check); p < 0.05 = significantly better |
| `rolling_<model>.csv` | `country, target, model, config, date, rolling_rmse`: RMSE of the last 6 forecasts up to `date`, main configs only (not A+X / B−X) |
| `selection_<model>.csv` | `country, target, model, feature, mae_A, mae_A+X, mae_B-X, mae_B, cw_add_stat, cw_add_p, cw_remove_stat, cw_remove_p, cw_add_p_adj, cw_remove_p_adj, evidence`: Clark–West A vs A+X (does X help alone?) and B−X vs B (is X needed in B?); p-values corrected with Benjamini–Hochberg within each test; `evidence` = `both`, `alone`, `in_B` or `none` |
| `mistral_answers.csv` | `target, config, origin, answer, fallback`: raw answer of every call; `fallback = True` when it could not be read and the last value was used |
| `importance_lightgbm.csv` | `target, config, feature, gain_share, gain_std, gain_cv, top3_share`: share of the total gain of each input over the 52 fits (mean, std, cv = std / mean, % of fits where it is in the top 3): a stable feature has a low `gain_cv` and a high `top3_share` |
| `figures/*.png` | charts for the report, from `common/src/report/plots.py --country <CC>` (needs matplotlib), run after all models: `rolling_rmse.png` (6-month RMSE of every model, with the months where an incentive amount changes), `forecasts.png` (observed share vs seasonal naive, LightGBM A, Elastic Net A, Mistral A), `noise.png` (std / σ_MAD of every stationary series), `importance_lightgbm.png` (top features of LightGBM B, mean ± std over the 52 fits) |
| `coefficients_elasticnet.csv` | `target, config, feature, coef_mean, coef_std, coef_cv, abs_coef_mean, nonzero_share, top3_share, sign_flip_share`: standardized coefficients over the 52 fits (configs A and B): mean, std, cv = std / mean \|coef\|, % of fits where the coefficient is not 0, where it is in the top 3 by size, and (among the non-zero fits) where its sign is opposite to the mean sign. A stable feature keeps its sign (`sign_flip_share` ≈ 0) and size |

**Models** (one per family, decided with the project partner)

| Family | Script | Configs | Forecast |
|---|---|---|---|
| Baseline | `baselines.py` (run first: reference of the MASE and of the DM test) | `none` | `seasonal_naive`: y(T + 1) = y(T − 11) |
| Regression | `elasticnet_model.py` (partner) | same as LightGBM | ElasticNet on standardized inputs (scaler fitted on the months up to T); `alpha` and `l1_ratio` chosen at each origin by `TimeSeriesSplit(5)` on the months up to T; predicts the stationary target, turned back into levels |
| Trees | `lightgbm_model.py` | `A` = lags 1–3 of the target + `month_sin/cos`; `B` = A + lags 1–3 of every exogenous feature (costs, charging points, incentive amounts and announced dummies; other targets excluded); `A+X` / `B-X` for each exogenous feature X (all its lags; features constant over the sample, e.g. the DE HEV grant, are left out) | predicts the stationary target, turned back into levels; fixed hyperparameters, refitted at each origin |
| LLM | `mistral_model.py` (Mistral 7B, local via Ollama) | `A` = the target series + month of the year; `B` = A + running costs, charging points, incentive amounts and announced dummies per car type, all in levels up to T | anonymised prompt (no country, names or years; series rescaled so the max is 10), the table of months up to T, JSON answer; temperature 0, fixed seed, answers cached in `results/cache/` |

## Assumptions

Vehicle assumptions are the **same for every country**, so costs can be compared:

| Parameter | Value |
|---|---|
| Petrol car | 6.5 l/100 km |
| Diesel car | 5.5 l/100 km |
| BEV | 18 kWh/100 km (charging losses included) |
| PHEV | 50% of the km electric at 19 kWh/100 km, 50% on petrol at 6.0 l/100 km |
| HEV | 5.0 l/100 km |

Country-specific charging parameters (constant over time):

| Country | `PUBLIC_TO_DOMESTIC_RATIO` | `HOME_CHARGING_SHARE` | Sources |
|---|---|---|---|
| IT | 2.1 | 0.80 | *to be documented* |
| DE | 1.77 | 0.72 | **Ratio:** vzbv position paper, 26.05.2025, p. 5: mid-2024 public price 67 ct/kWh AC and 75 ct/kWh DC (Edison Media Charging Radar) vs a household price of 40.22 ct/kWh (BDEW). Mean (67 + 75) / 2 = 71 ct, and 71 / 40.22 = 1.77. A cross-check, LichtBlick Ladesäulencheck 2024, gives 1.44. **Share:** Nationale Leitstelle Ladeinfrastruktur, *Ladeinfrastruktur nach 2025/2030*, Neuauflage 2024, p. 26: home-charging share in 2023 = 70–74%, mid-point 72% |

## Status by country

| Table | IT | DE |
|---|---|---|
| ev_monthly | ✅ | ✅ |
| fuel_prices | ✅ | ✅ |
| electricity_prices | ✅ | ✅ |
| population | ✅ | ✅ (Eurostat on 1 January, interpolated and extrapolated) |
| charging_points | ✅ (`charging_points_ac/dc` instead of `normal/fast`: not used by the models) | ✅ (BNetzA) |
| incentives | ✅ (`06_incentives.py`) | ✅ (`common/src/build_incentives.py`) |
| final dataset | ⚠️ only the model features in levels (`interim/italy_features_aggregated`, 14 columns), not the full `<country>_dataset` | ✅ (`DE/src/06_build_dataset.py`) |
| model dataset | ✅ (`IT/src/07`–`09`, completed by `common/src/complete_processed.py`): same 45 columns; the stationarity report confirms the same transformations as the shared rule | ✅ (`DE/src/07_build_model_dataset.py`) |
| models | ✅ seasonal naive, Elastic Net, LightGBM, Mistral | ✅ seasonal naive, Elastic Net, LightGBM, Mistral |
