# Bike-Share Demand Planner with Explainable Forecasts — Explanation Method, Limitations & Validation

**System & Scope:** Implemented on the **Mobility Demand Modeling System** (`src/mobility_demand`); model-faithful, zero-leakage explanations anchored at forecast origin `(D - 1) 23:00:00`.

---

## 1. Model-Faithful Explanation Mechanics & Zero-Jargon Translation

To ensure switching the active forecasting model dynamically updates predictions, error metrics, and explanations together, [`generate_model_explanation`](../src/mobility_demand/explainability/natural_language.py) dispatches by model family using only information observed at or before `(D - 1) 23:00:00`:

- **`HistGradientBoosting (TUNE-R5)`:** Computes exact **TreeSHAP** (`shap.TreeExplainer`) over the 24 hourly feature rows produced at forecast origin (`reconciliation_abs_error = 1.819e-12 <= 1e-10` against the model's `24 * phi_0` baseline). Feature contributions sum into five semantic domain concepts (`FACTOR_GROUP_MAP`): *Time of day*, *Day of week and holiday schedule*, *Seasonal calendar and year-over-year level*, *Demand at this hour during previous weeks*, and *Demand observed during recent days*.
- **`SeasonalNaiveBaseline`:** Traces the exact historical lookup rule directly, citing the observed rental count and timestamp seven days earlier (`t - 168h`, or fallback tier) with zero synthetic SHAP values.
- **`ClassicalMSTLArimaForecaster`:** Decomposes each forecast hour into `ARIMA(2,0,1)` trend level plus 24-hour daily and 168-hour weekly seasonal components (reconciling additive components within `<= 1e-2` rentals).

Daily explanations report projected total rentals versus a 56-day pre-origin **comparable working/non-working day reference**, while Top-3 peak-hour cards explain both why each surge hour exceeds the day's average hourly volume (`+/- rentals`) and why it differs from the typical comparable hour. A strict regex guard (`assert_no_technical_jargon`) enforces **`0` raw variable leaks** (`hum`, `lag_168h`, `workingday`, `atemp`, `hr_sin`, etc.) across all operator narratives.

---

## 2. Methodological Limitations & Honest Uncertainty

1. **Statistical Attribution vs. Real-World Causality:** TreeSHAP quantifies how the ensemble allocates predicted variance across correlated training inputs; it does not estimate causal price or weather elasticity.
2. **Covariance Splitting Across Autoregressive Lags:** Because lagged demand features (`24h`, `168h`, `336h`) and trailing rolling statistics move together, tree splits distribute credit across correlated historical inputs and can exhibit mean-reverting thresholds when isolated lags move asynchronously.
3. **Piecewise-Constant Tree Plateaus:** Axis-aligned tree leaves assign identical predictions across narrow feature intervals, causing small perturbations inside a single leaf bucket to yield exact `0.0` forecast change (`INCONCLUSIVE`).
4. **Excluded Target Weather & Sparse Calendar Anomalies:** Realized UCI target-day weather is excluded at `(D - 1) 23:00:00` (`LeakageError`), leaving sudden target-day storms (`weathersit >= 3`, `86.37` MAE slice) unmodeled in Regime A. Similarly, only 21 holidays exist across 2011–2012, and UCI encodes Christmas Eve (`2012-12-24`) as `workingday=1, holiday=0`. To communicate risk honestly, the UI surfaces model-specific calibrated **80% empirical prediction intervals** (`89.85%` holdout coverage for HistGBR; `78.51%` pre-test calibration; plus per-day observed coverage `%`) and explicit **`Lower Forecast Reliability`** banners triggered strictly from forecast-time calendar support and prior-day volatility cues.

---

## 3. Counterfactual Perturbation Validation

My validation pipeline (`scripts/run_explanation_validation.py`) tests explanation faithfulness without creating inconsistent synthetic rows (`isolated_raw_probe` edits are flagged `[INVALID_TEST]`): when perturbing historical demand concepts (*Pre-Origin Ridership Momentum*), it scales coherent pre-origin observations (`<= origin`) before invoking `build_features()` to recompute every dependent lag and rolling trend consistently.

Across all **28 holdout test days (`2012-12-04` to `2012-12-31`)**:
- **Concept-Group Directional Sign Match:** **`86.7%`** (`65 / 75` conclusive coherent momentum and holiday schedule counterfactuals; `100%` on momentum downturns and commute holiday toggles).
- **Magnitude Correlation (`Pearson r`):** **`0.9135`** between concept-group TreeSHAP shifts and live counterfactual model shifts.
- **Additivity Reconciliation & Jargon Safety:** **`1.819e-12`** max absolute error and **`0` raw feature name leaks** across all `112` generated day and peak-hour narratives.
- **Interactive Verification & Baseline `+0 Bikes` Proof:** On `Explanation & Trust` (`POST /forecasts/{id}/perturbations`), operators can live-shift pre-origin momentum or toggle the calendar schedule (`<100ms` warm response); switching to `Seasonal Naive` while toggling tomorrow's holiday schedule yields an exact **`+0 bikes` change**, proving explanations never fabricate covariate sensitivity the baseline lacks.
