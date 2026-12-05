# Explainability Method Audit (Phase 0 Audit)

**Inspected Modules:** `src/mobility_demand/explainability/{schema,feature_attribution,baseline_explanation,natural_language,validation}.py`, `src/mobility_demand/uncertainty/calibrator.py`, `src/mobility_demand/api/service.py`, `app/pages/02_Explanation_and_Trust.py`, `reports/explanation_validation.json`.

---

## 1. Per-Model Attribution Fidelity Audit

The system strictly enforces **model-specific attribution** via `generate_model_explanation` dispatch (`natural_language.py` L158-173) rather than forcing `TreeSHAP` onto non-tree models or using static generic prose:

| Model (`model_key`) | Actual Attribution Engine | Daily Contribution Math | Peak-Hour Math (Top 3 Hours) | Fidelity Assessment |
| --- | --- | --- | --- | --- |
| **`hist_gradient_boosting`** | Exact `shap.TreeExplainer(model.estimator)` (`feature_attribution.py`) | Sums hourly SHAP across all `24` hours per feature group (`FACTOR_GROUP_MAP`: 5 mutually exclusive groups). Verified additive: $\hat{y}_{\text{raw}}(x) = \phi_0 + \sum_g \phi_g(x)$, max reconciliation error `< 1e-2`. | Selects `argsort(preds)[::-1][:3]`; reports top 3 absolute grouped TreeSHAP factors vs `explainer.expected_value` ($\phi_0$). | **Faithful.** No double counting. Note: `daily_summary_text` reconciles SHAP vs `24 * phi_0` AND compares total vs 56d comparable-day mean. |
| **`seasonal_naive_weekly`** | Rule lookup attribution (`explain_baseline_forecast`) | Reports `pred_daily_total - comparable_reference_total` with exact match count out of `24` (`t-168h` vs fallback). | Cites exact lookup timestamp `t - 168h` (e.g., `"Tuesday Dec 18 at 08:00"`) or exact fallback tier, plus delta vs comparable reference. | **Faithful.** Directly traces deterministic lookup rule. Does not fabricate SHAP. |
| **`classical_mstl_arima`** | Exact decomposition (`explain_classical_forecast`) | Uses stored `deseasonalized_forecast.sum()` (`ARIMA(2,0,1)`) and `weekly_seasonal_component.sum()` (`s168`). Reconciles clipped sum `deseason + s24 + s168` vs `preds`. | Lists 3 exact additive components per peak hour: `s24[i]` (daily cycle), `s168[i]` (weekly cycle), and `deseason[i]` (trend). | **Faithful.** Minor audit note: `daily_evidences` omits `s24.sum()` assuming ~0 daily cycle sum. |

---

## 2. Plain-Language Mapping, Model Switching & Reference Baseline

- **Comparable-Day Baseline (`compute_comparable_day_reference`):** Mathematically explicit trailing 56-day pre-origin hourly mean restricted to matching day type (`workingday == 1` vs `workingday == 0`), guaranteeing day-type fairness (holidays/weekends compare to non-working history).
- **Zero Raw Identifier Leakage:** `FACTOR_GROUP_MAP` translates all internal columns into 5 human concepts, verified programmatically on every `daily_summary_text` and `peak.summary_text` by `assert_no_technical_jargon(FORBIDDEN_OPERATOR_JARGON)`.
- **Model Switching:** Verified in `tests/explainability/test_explainability_and_uncertainty.py` and `tests/app/test_streamlit_pages.py` — switching models changes predictions, error metrics, daily prose, peak drivers, and attribution methods.
- **Unusual-Day & Holiday Treatment (`calibrator.assess_target_day`):** Uses exclusively forecast-time signals (`holiday == 1`, `< 6` matching season/weekday/holiday history days, trailing 7d volatility `> 1.4 * 60d std`, or yesterday total outside `[q10, q90]`). Target-day weather is explicitly cited as excluded (not used as trigger).

---

## 3. Perturbation Validation Audit (`reports/explanation_validation.json`)

**Scope & Outcome Classification (Four-Way Honest Reporting):**
Run across `4` representative holdout dates (`2012-12-04`, `2012-12-14`, `2012-12-25`, `2012-12-31`): **`27` total checks**.

| Date (Peak Hour) | Total | PASS | FAIL | INCONCLUSIVE | INVALID_TEST | Valid Conclusive Pass Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `2012-12-04` (`08:00`) | `7` | `4` | `2` | `0` | `1` | `66.7%` (`4 / 6`) |
| `2012-12-14` (`08:00`) | `7` | `4` | `2` | `0` | `1` | `66.7%` (`4 / 6`) |
| `2012-12-25` (`08:00`, Holiday) | `6` | `2` | `2` | `1` | `1` | `50.0%` (`2 / 4`) |
| `2012-12-31` (`17:00`) | `7` | `4` | `2` | `0` | `1` | `66.7%` (`4 / 6`) |
| **Combined Total** | **`27`** | **`14`** | **`8`** | **`1`** | **`4`** | **`63.6%` (`14 / 22`)** |

**Honest Analysis of Failures & Limitations:**
1. **`4` `INVALID_TEST` checks:** Intentional consistency probes (`Isolated 7d mean without trend update`) mutating `recent_7d_mean` without updating `recent_trend_7d_vs_28d` cleanly demonstrate why un-rebuilt row edits are invalid counterfactuals.
2. **`1` `INCONCLUSIVE` check:** On `2012-12-25 08:00`, halving `lag_24h` (`66.0 -> 33.0`) kept `HistGBR` inside the same piecewise-constant tree leaf (`delta == 0.0`).
3. **`8` `FAIL` checks:** Notably, **`Trailing 7-day regime uplift` failed on all `4` test dates** (`deltas: -3.0, -82.7, -2.1, -13.7`), and `Multi-week same-hour uplift` failed on `Dec 04 (-17.4)` and `Dec 31 (-23.8)`. Because unconstrained `HistGradientBoostingRegressor` trees learn non-monotonic splits across correlated lag/trend ratios (`recent_7d_mean` vs `recent_28d_mean` vs `lag_24h`), global local SHAP additivity does not imply global monotonic counterfactual response across large (+25–40%) multi-day scaling.
4. Perturbation checks currently evaluate `HistGBRForecaster` only; Baseline (`t-168h`) shifts linearly `1:1` by definition and MSTL+ARIMA would require full `MSTL` refit.

---

## 4. Concrete Audit Bugs / Gaps Found in Current Implementation

1. **Bug EX-01 (Phase 1 DB/API Hydration Approximation in `api/service.py`):**
   - `ForecastRunRecord` stores `predicted_daily_total` and `comparable_reference_total`, **omitting `model_expected_daily_baseline`** (set to `None` on DB reload in `_hydrate_explanations`).
   - `ForecastExplanationRecord` omits `comparable_reference_demand` per peak hour, causing `_hydrate_explanations` (lines `149-151` of `src/mobility_demand/api/service.py`) to compute `ref_val = pred_val - sum(top3_group_shaps)`. On `HistGBR`, TreeSHAP contributions are relative to training average `phi_0` — **NOT** the 56-day comparable-day mean — so hydrated `comparable_reference_demand` returned by `GET /forecasts/{id}` and shown in Streamlit's Peak table can diverge slightly from `compute_comparable_day_reference`!
   - **Remediation for Next Phase:** Store `model_expected_daily_baseline` on `forecast_runs` and `comparable_reference_demand` on `forecast_explanations` (additive migration `0004`), or cache exact `PeakHourExplanation` reference values cleanly.
2. **Gap EX-02 (`02_Explanation_and_Trust.py` Direct Model Refit & `perturbation_validation=None`):**
   - `app/components/api_client.py` sets `perturbation_validation=None`, while lines `193-232` of `02_Explanation_and_Trust.py` still fit `HistGBRForecaster` directly inside Streamlit for the interactive slider instead of calling a FastAPI endpoint.
