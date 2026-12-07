# Problem Analysis — Bike-Share Demand Planner with Explainable Forecasts

## 1. What Problem Am I Solving?

A city bike-share operator needs to predict **hourly bike rental demand (`cnt`) for all 24 hours of the next calendar day** (`00:00` through `23:00`) before that target day begins. In addition to numeric forecasts, operations staff need **model-faithful, plain-language explanations**, **honest uncertainty signals on unusual days**, and **actionable aggregate operational recommendations** so they can schedule fleet preparation and redistribution ahead of demand peaks.

## 2. Why Does This Problem Matter?

Bike-share demand exhibits sharp bimodal commuter peaks on working days, midday recreational peaks on weekends, and strong sensitivity to seasonal cycles, holidays, and recent demand regimes. Without reliable 24-hour-ahead demand forecasts:

- Fleet teams react too late to morning (`07:00–09:00`) and evening (`17:00–19:00`) demand surges.
- Operational planning over- or under-allocates staffing and redistribution windows on holidays and transitional weeks.
- Black-box forecasts without transparent explanations fail to earn operator trust.

## 3. Who Consumes the Solution?

- **Primary user:** Bike-share operations staff (non-data-scientists) via an interactive Streamlit dashboard.
- **Secondary consumer:** ML/engineering reviewers evaluating forecasting rigor, leakage safety, experimental comparison, and software quality.

## 4. Inputs and Expected Outputs

### Inputs (Strictly Forecast-Origin Legitimate)
At forecast origin $t_0$ (prior to target day $D$, i.e., `<= D - 1 day 23:00`):
- **Historical observations** up to $t_0$: hourly timestamps and historical rental counts (`cnt`), plus historical metadata where timestamped prior to $t_0$.
- **Known-in-advance calendar attributes** for the 24 target hours of day $D$: hour of day, day of week, month, season, weekend flag, holiday indicator, working-day indicator.
- **Weather treatment:** Observed target-day weather from the UCI dataset is **excluded** from primary forecast features because actual weather is not legitimately known at $t_0$ without an archived forecast input.

### Outputs
For each of the 24 target hours ($h \in \{0, \dots, 23\}$) of day $D$:
1. Point forecast $\hat{y}_{D,h}$ (`predicted_demand`, non-negative).
2. Daily total predicted demand $\sum_{h=0}^{23} \hat{y}_{D,h}$ and comparison against a comparable typical day.
3. Top 3 predicted peak hours with expected rentals.
4. Model-faithful plain-language daily and peak-hour explanations with quantified contributions (reconciled for additive tree explanations, rule-faithful for seasonal naive baseline).
5. Pre-test calibrated uncertainty / reliability signals (flagging unusual days without future leakage).
6. Aggregate operational preparation & redistribution window recommendations (explicitly scoped to system-wide demand, not station-level inventory).

## 5. Constraints & Hard Rules

1. **Untouched 28-day final test period:** Final 28 complete days (`672` hourly observations) reserved strictly for out-of-sample rolling daily evaluation.
2. **Rolling forecast origin:** All 24 hourly predictions for day $D$ must be generated from a single forecast origin before day $D$ starts; hour `09:00` actuals on day $D$ cannot inform hour `23:00` on day $D$.
3. **No target-day weather leakage:** Observed UCI weather on day $D$ is unavailable at forecast origin $t_0$.
4. **Three distinct model families:**
   - Model A: Seasonal naive baseline (same hour last week, $t - 168\text{h}$).
   - Model B: Feature-based ML model (`HistGradientBoostingRegressor` primary candidate).
   - Model C: Classical time-series benchmark (e.g., SARIMA or justified classical alternative).
5. **Hyperparameter tuning:** Tune at least three meaningful settings on chronological pre-test validation only.
6. **CPU runtime budget:** Complete 28-day rolling evaluation in under 10 minutes on CPU.
7. **Model-faithful explainability:** Changing the model selector in the UI must dynamically switch forecasts, metrics, explanations, and recommendations; no raw feature names (`hum`, `cnt`, `lag_168`) in operator text.

## 6. Difficult Cases & Core Intellectual Challenge

### Core Intellectual Challenge
Multi-horizon (24-hour-ahead) hourly forecasting under **strict forecast-origin isolation** coupled with **model-faithful, quantitatively reconciled natural-language explanations**:
- Most naive tabular pipelines accidentally leak same-day hours (`lag_1`, rolling means including target day) or future observed weather (`temp`, `hum`, `windspeed`).
- A single daily origin means lags shorter than 24h (`t-1`, `t-2`) are unavailable for late-day hours unless recursively predicted (which compounds error) or restricted to horizon-safe lags (`>= 24h` for `00:00`, or `origin_offset >= 1` relative to $t_0$ — specifically for a uniform feature contract across all 24 hours, lags anchored to $t_0$ or $\ge 24\text{h}$ ensure zero target-day dependence).
- Holidays and rare calendar combinations exhibit large structural demand shifts with sparse historical support.
- Translating grouped SHAP attributions into non-technical, causally honest, numerically reconciled operator explanations requires careful reference-day design and perturbation validation.

## 7. Prioritized Engineering Roadmap

1. **Foundation & Audit:** Environment (`uv`, Python 3.12), Git (`main` / `rap-assignment`), requirement traceability, architecture.
2. **Data Engineering & EDA:** Reproducible UCI dataset download, schema/continuity validation, EDA visualizations.
3. **Leakage-Safe Feature Contract:** `build_features(history, target_timestamps, forecast_origin)` + adversarial leakage test suite.
4. **Models & Evaluation:** Seasonal naive baseline, HistGradientBoostingRegressor, classical time-series benchmark, chronological tuning (>=3 dimensions), 28-day rolling backtest (<10 min CPU).
5. **Explainability, Validation & Uncertainty:** TreeSHAP grouped attributions + baseline explanation + counterfactual perturbation checks + pre-test residual calibration & holiday warnings + aggregate recommendations.
6. **Streamlit Dashboard & Final QA:** Operator-centric multi-view app, full test suite, Ruff checks, CI workflow, complete documentation & demo script.
