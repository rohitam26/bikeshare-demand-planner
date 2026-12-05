# Explanation Methodology Write-Up

**System:** Mobility Demand Modeling System — Explainable Bike-Share Operations  
**Scope:** Model-faithful, leakage-free day-ahead demand explanations served via FastAPI (`src/mobility_demand/explainability/` & `api/`) for non-technical operations staff.

---

## 1. Model Fidelity Over Generic Explanations

Explanations reflect how the **currently selected model** computes its predictions rather than rendering static heuristics:

1. **`hist_gradient_boosting` (`HistGBRForecaster`, Selected):** Computes exact **TreeSHAP** (`shap.TreeExplainer`) over the exact 24 hourly feature vectors constructed at `(D - 1) 23:00:00`.
2. **`seasonal_naive_weekly` (`SeasonalNaiveBaseline`):** Traces the exact lookup timestamp seven days earlier ($t - 168\text{h}$) or documented pre-origin fallback tier (`t - 336h` / hourly median).
3. **`classical_mstl_arima` (`ClassicalMSTLArimaForecaster`):** Reports exact additive decomposition components (`ARIMA(2,0,1)` deseasonalized trend + 24h daily seasonal curve + 168h weekly seasonal curve).

---

## 2. Plain-Language Grouping, Reconciliation & Baseline Persistence

All internal column identifiers (`lag_168h`, `cnt`, `hum`, `hr_sin`, `max_leaf_nodes`) are blocked from operator text via `assert_no_technical_jargon(FORBIDDEN_OPERATOR_JARGON)`. TreeSHAP attributions sum without overlap into five domain concepts (*Time of day*, *Day of week & holiday schedule*, *Seasonal calendar & year level*, *Demand at this hour in previous weeks*, *Demand observed during recent days*), satisfying additive reconciliation within `< 1e-2`:

$$\hat{y}_{\text{raw}}(x) = \phi_0 + \sum_{g \in \text{groups}} \phi_g(x)$$

Per remediation `EX-01` (`202612050004_explanation_baselines.sql`), operational database storage persists `model_expected_daily_baseline` ($24\phi_0$) and the **trailing 56-day comparable day-type reference** (`comparable_reference_total` daily; `comparable_reference_demand` per top-3 peak hour) independently, guaranteeing exact reload parity without inferring historical baselines by subtracting SHAP attributions.

---

## 3. Uncertainty, Perturbation Validation & Limitations

- **Empirical 80% Uncertainty:** Pre-test hourly residual quantiles `[q10, q90]` (`2012-11-06`–`2012-12-03`, `78.51%` in-calibration) achieve **`86.42%` out-of-sample 28-day coverage** (`mean width = 159.36` rides/hr). Unusual-day warnings rely strictly on forecast-time signals (`holiday=1`, rare calendar support `< 6` days, 7d volatility spike, yesterday outside `[q10, q90]`).
- **Counterfactual Perturbation Validation (`EX-02`):** Both offline (`reports/explanation_validation.json`: `14 PASS, 8 FAIL, 1 INCONCLUSIVE, 4 INVALID_TEST` — `63.6%` conclusive valid) and live FastAPI `POST /forecasts/{id}/perturbations` mutate strictly pre-origin history (`t - 168h`, `recent_7d_mean`) or calendar flags (`holiday`), rejecting target-day weather/counts with HTTP `422` and preserving non-causal limitations clearly.
