# Explanation Methodology Write-Up

**Project:** Mobility Demand Modeling System — Bike-Share Demand Planner with Explainable Forecasts  
**Author Scope:** Model-faithful, leakage-free day-ahead explanations served through FastAPI from the `(D - 1) 23:00` forecast origin.

---

## 1. How the Explanation Layer Works

Explanations are dispatched strictly by model family inside `src/mobility_demand/explainability/natural_language.py` (`generate_model_explanation`) so switching the active model updates predictions, metrics, and narratives together rather than rendering generic boilerplate:

- **Gradient Boosting (`HistGBRForecaster`, Selected):** Uses exact **TreeSHAP** (`shap.TreeExplainer(model.estimator)`) over the 24 hourly feature rows built at `forecast_origin` (`feature_attribution.py`). Group attributions sum without double-counting into five human-readable domains (`FACTOR_GROUP_MAP`): *Time of day*, *Day of week and holiday schedule*, *Seasonal calendar and year-over-year level*, *Demand at this hour during previous weeks*, and *Demand observed during recent days*. Daily predictions reconcile against $24\phi_0$ (`model_expected_daily_baseline`) within numerical tolerance (`reconciliation_abs_error < 1e-2`), and Top-3 peak hours (`argsort(predictions)[::-1][:3]`) report the leading local TreeSHAP drivers.
- **Seasonal Naive (`SeasonalNaiveBaseline`):** Traces the exact lookup rule directly (`explain_baseline_forecast` in `baseline_explanation.py`), citing the observed count and exact timestamp seven days prior ($t - 168\text{h}$) or the deterministic pre-origin fallback tier ($t - 336\text{h}$, same-hour median, overall median). No synthetic SHAP values are attached.
- **Classical Time-Series (`ClassicalMSTLArimaForecaster`):** Explains forecasts directly via its exact additive decomposition components (`explain_classical_forecast`): `ARIMA(2,0,1)` deseasonalized trend level plus 24-hour daily seasonal (`s24`) and 168-hour weekly seasonal (`s168`) terms, reconciled against zero-clipped predictions.
- **Comparable-Day Reference Values:** `compute_comparable_day_reference` computes the trailing 56-day pre-origin hourly mean matched to the target date's `workingday` vs. non-working/holiday calendar regime. Under additive migration `202612050004_explanation_baselines.sql`, PostgreSQL/SQLite persistence (`EX-01` fix) stores `comparable_reference_total`, per-peak `comparable_reference_demand`, `peak_rank`, and `model_expected_daily_baseline` independently—never deriving comparable baselines by subtracting SHAP attributions.
- **Operator Language Guard:** Every daily and peak-hour narrative passes `assert_no_technical_jargon`, blocking internal column or parameter identifiers (`lag_168h`, `cnt`, `hum`, `hr_sin`, `max_leaf_nodes`, etc.) from user-facing prose.

---

## 2. Limitations

1. **SHAP Attribution Is Not Causal:** TreeSHAP measures how the trained gradient-boosted trees allocate differences relative to their training expectation ($\phi_0$), not causal interventions on city ridership.
2. **Non-Linear Tree Thresholds & Flat Plateaus:** `HistGradientBoostingRegressor` (`max_leaf_nodes=31`, `max_depth=None`) partitions inputs into piecewise-constant leaves. Small historical perturbations inside a leaf produce exact `0.0` prediction change (`INCONCLUSIVE`), while larger regime perturbations can cross non-monotonic splits.
3. **Correlated Historical Features:** Lag and rolling features (`lag_24h`, `lag_168h`, `lag_336h`, `same_hour_rolling_mean_4w`, `recent_7d_mean`, `recent_trend_7d_vs_28d`) move together in reality, causing attribution to split across related tree features and producing mean-reverting threshold interactions when multi-day averages shift.
4. **Target-Day Weather Shocks Cannot Be Anticipated:** Realized UCI target-day weather (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) is structurally excluded at `(D - 1) 23:00` (`LeakageError`), so unexpected target-day storms (`weathersit=3`, `95.30` MAE slice) cannot be explained in advance.
5. **Sparse Unusual Calendars:** Only `21` US/DC holidays exist across 2011–2012, and shoulder dates like Christmas Eve (`2012-12-24`, `workingday=1, holiday=0`) share weekday calendar flags despite irregular demand (`DayReliabilityAssessment` signals unusual regimes strictly from forecast-time calendar/volatility cues).

---

## 3. How I Validated It

- **Initial Problem Identified in Git History (`6d33360^` -> `6d33360`):** The initial validation script modified single raw feature columns (`lag_168h` or `recent_7d_mean`) inside the pre-built feature matrix without updating derived rolling averages or `recent_trend_7d_vs_28d`, creating inconsistent inputs and yielding only **`13 / 27` (`48.1%`)** passing checks.
- **History-Consistent Rebuild Remediation (`commit 6d33360` & Backend `EX-02`):** I refactored `validate_histgbr_perturbations` (`src/mobility_demand/explainability/validation.py`) and wired `POST /forecasts/{forecast_id}/perturbations` so historical demand checks mutate pre-origin counts (`history <= origin`) and invoke `build_features` to recompute every dependent lag and rolling statistic consistently (`history_consistent` mode). Intentionally inconsistent isolated column probes remain in the audit flagged explicitly as **`INVALID_TEST`**.
- **Verified Check Breakdown (`reports/explanation_validation.json` across `2012-12-04`, `12-14`, `12-25`, `12-31`):** Out of `27` total checks:
  - **`14 PASS`**, **`8 FAIL`**, **`1 INCONCLUSIVE`** (`Dec 25 lag_24h` drop: `194.4 -> 194.4`, `delta = 0.0`), and **`4 INVALID_TEST`** (`isolated_raw_probe` consistency checks).
  - Excluding `4` invalid raw-row probes and `1` plateau check yields **`14 / 22` (`63.6%`) valid conclusive agreement** (`51.9%` overall).
- **Why the 8 Failed Checks Remain Failed:** All four **`Trailing 7-day regime uplift (+25%)`** probes failed (`-3.0`, `-82.7`, `-2.1`, `-13.7`), alongside two multi-week uplifts (`Dec 04`: `-17.4`, `Dec 31`: `-23.8`) and two single-week checks (`Dec 14` uplift: `-11.5`; `Dec 25` drop: `+1.8`). Rebuilding all dependent rolling statistics simultaneously pushes correlated features (`recent_7d_mean`, `recent_trend_7d_vs_28d`, `lag_24h`) across non-monotonic negative splits learned on historical cool-down/mean-reversion episodes. Keeping these `8 FAIL` rows unadjusted honestly documents tree sensitivity boundaries.
- **What Holiday Counterfactuals Demonstrate (and Do Not Demonstrate):** Toggling `holiday: 0 -> 1` and `workingday: 1 -> 0` on normal weekday commute peaks passed **`3 / 3` checks** (`-257.8` on Dec 04, `-183.5` on Dec 14, `-135.1` on Dec 31). This confirms `HistGBR` relies strongly on known-ahead holiday flags when predicting commute reductions; it does **not** prove causal demand elasticity, nor does it fix `SeasonalNaive`/`MSTL` insensitivity (which are honestly marked `INCONCLUSIVE` via FastAPI `/perturbations`).
