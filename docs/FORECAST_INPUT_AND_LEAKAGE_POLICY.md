# Forecast Input & Leakage Policy (Phase 0 Freeze)

**Forecast Contract:** All `24` hourly predictions (`00:00:00` to `23:00:00`) for target date $D$ are generated strictly at a single daily cutoff:
$$\text{forecast\_origin}(D) = (D - 1\text{ day})\ 23{:}00{:}00$$

This contract is enforced programmatically in `src/mobility_demand/features/contract.py` (`assert_forecast_origin_integrity`), `src/mobility_demand/features/builder.py` (`build_features`, `build_training_dataset`), `src/mobility_demand/forecasting/rolling_origin.py`, and tested continuously by `tests/leakage/test_leakage_prevention.py` (`6` adversarial leakage tests).

---

## 1. Boundary Audit Across Every Pipeline Stage

| Boundary Check | Audited Implementation | Enforcement Mechanism | Audited Verdict |
| --- | --- | --- | --- |
| **Target-day actual demand (`cnt`, `casual`, `registered`)** | `FORBIDDEN_TARGET_OBSERVED_COLUMNS`, `rolling_origin.py` L76 & L104 | Excluded from `FeatureConfig.feature_columns`; `actual_demand` joined **only after** `predict_day` returns. | **Safe / Leak-Free** |
| **Target-day weather (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`)** | `FORBIDDEN_TARGET_OBSERVED_COLUMNS`, `builder.py` L119 | Never read in `build_features` or `build_training_dataset`; `test_same_day_weather_mutation` confirms bit-identical outputs. | **Safe / Leak-Free** (Note: pre-origin weather in `EXP-33-HISTWX` remained research-only.) |
| **Lag features (`lag_24h`..`lag_336h`)** | `FeatureConfig.__post_init__` (`builder.py` L61-66, L163-181) | Any `lag < 24` raises `LeakageError`; at runtime each `ref_ts = ts - delta` asserts `ref_ts <= origin`. Missing hours use deterministic fallbacks strictly `<= origin`. | **Safe / Leak-Free** |
| **Rolling statistics** | `builder.py` L136-206 (`build_features`) & L307-355 (`build_training_dataset`) | `recent_24h_*`, `recent_7d_mean`, `recent_28d_mean`, `recent_trend_7d_vs_28d` anchor on `origin`; `same_hour_rolling_*_4w` iterates weeks back `<= origin`. Constant within a day (verified by `nunique() == 1`). | **Safe / Leak-Free** |
| **Training-window boundaries** | `rolling_origin.py` L76, `gradient_boosting.py` L61-93, `classical_forecaster.py` L55-72 | Slicing `history = work[work["timestamp"] <= origin]` before `.fit()`; `build_training_dataset` updates causal grid for day $D$ **only after** emitting day $D$ rows; `Classical` asserts `self._fitted_origin == origin`. | **Safe / Leak-Free** |
| **Completed test-day history propagation** | `rolling_origin.py` L74-95 (`refit_each_day=True`, `refit_every_n_days=1`) | Day $D$'s observed counts become part of `history` only for origins $\ge D\ 23{:}00{:}00$ (i.e., forecasting day $D+1$ onward). | **Safe / Leak-Free** |
| **Residual calibration & reliability** | `uncertainty/calibrator.py`, `scripts/run_evaluation.py` L37-51 | Quantiles (`q10`, `q90`) fitted strictly on pre-test validation (`2012-11-06`–`2012-12-03`); `assess_target_day` inspects only pre-origin history & target calendar. | **Safe / Leak-Free** |

---

## 2. Complete Classification of All Raw Columns & Engineered Features

Required Policy Categories:
1. **Known in advance:** Deterministically known from the target timestamp & official calendar schedule prior to `(D-1) 23:00`.
2. **Known only from past observations:** Derived exclusively from timestamps `<= (D-1) 23:00` (lags `>= 24h`, trailing pre-origin rolling stats).
3. **Forecast-dependent:** Inputs that *would* require an external day-ahead forecast feed (e.g., Numerical Weather Prediction weather forecast for day $D$) if ever added cleanly in future work. **None are used or synthesized in this system.**
4. **Unavailable at forecast time:** Ground-truth observations on target day $D$ (target-day demand & UCI observed target-day weather). Strictly excluded from forecasting features.

| Column / Feature Name | Source | Policy Classification | `FeatureAvailability` in `contract.py` | Operational Usage & Notes |
| --- | --- | --- | --- | --- |
| `timestamp` (target) | Target grid | Known in advance | Schedule index | Target hours `D 00:00`..`D 23:00`. |
| `hr`, `hr_sin`, `hr_cos` | `calendar.py` | Known in advance | `known_in_advance` | Hour of day + 24h cyclic encoding. |
| `weekday`, `weekday_sin`, `weekday_cos` | `calendar.py` | Known in advance | `known_in_advance` | UCI weekday (`0=Sun..6=Sat`) + 7d cyclic. |
| `mnth`, `season`, `yr`, `day_of_year`, `doy_sin`, `doy_cos` | `calendar.py` | Known in advance | `known_in_advance` | Calendar month, astronomical season, trend year, annual cycle. |
| `is_weekend`, `holiday`, `workingday` | `calendar.py` | Known in advance | `known_in_advance` | Published US/DC holiday schedule + derived flags. |
| `lag_24h` | `builder.py` | Known only from past observations | `derived_from_history` | Demand at `t - 24h` (`<= (D-1) 23:00` even for `t = D 23:00`). |
| `lag_48h`, `lag_72h` | `builder.py` | Known only from past observations | `derived_from_history` | Supported in schema; excluded in `TUNE-C4` winner (`lags=[24, 168, 336]`). |
| `lag_168h`, `lag_336h` | `builder.py` | Known only from past observations | `derived_from_history` | Demand 1 week and 2 weeks earlier (`<= origin`). |
| `same_hour_rolling_mean_4w`, `same_hour_rolling_std_4w` | `builder.py` | Known only from past observations | `derived_from_history` | Mean & std across past 4 weeks same hour (`<= origin`). |
| `recent_24h_mean`, `recent_24h_std` | `builder.py` | Known only from past observations | `derived_from_history` | Trailing 24h ending at `(D-1) 23:00`; constant across day $D$. |
| `recent_7d_mean`, `recent_28d_mean`, `recent_trend_7d_vs_28d` | `builder.py` | Known only from past observations | `derived_from_history` | Trailing 168h / 672h averages & regime shift ending at origin. |
| `instant` (UCI row ID) | `hour.csv` | Unavailable / Not used | Ignored | Sequential dataset index never used as feature. |
| `dteday` | `hour.csv` | Calendar key only | Schedule index | Parsed into `timestamp`; never fed directly as string feature. |
| *Forecasted NWP temperature / humidity / precip* | *(Absent in UCI)* | **Forecast-dependent** | *Not implemented* | **Policy:** Do NOT treat UCI observed `temp/hum/weathersit` as synthetic NWP forecasts. |
| `temp`, `atemp`, `hum`, `windspeed`, `weathersit` (target day $D$) | `hour.csv` | Unavailable at forecast time | `unavailable_at_origin` | In `FORBIDDEN_TARGET_OBSERVED_COLUMNS`; excluded & mutation-tested. |
| `cnt`, `casual`, `registered` (target day $D$) | `hour.csv` | Unavailable at forecast time | `evaluation_only` | Evaluation ground truth only; joined post-prediction. |

---

## 3. Target-Day Weather Policy Statement

1. UCI Bike Sharing records **realized historical weather** on day $D$, not archived day-ahead weather forecasts emitted on day $D-1$.
2. Treating target-day `temp`, `atemp`, `hum`, `windspeed`, or `weathersit` as model inputs constitutes severe future-information leakage and violates `FORBIDDEN_TARGET_OBSERVED_COLUMNS`.
3. Note on `EXP-33-HISTWX` (`reports/advanced_experiments/advanced_experiments.json`): Pre-origin **yesterday's weather** (`t - 24h`) is strictly available at `(D-1) 23:00` and improved pre-test validation MAE (`49.10` / `55.12` vs `49.91` / `56.14`), proving weather signal exists prior to origin without leakage; however, **frozen baseline `TUNE-C4` (`41.1099` MAE) uses demand + calendar features only**, avoiding extra weather-feed dependencies in production.
