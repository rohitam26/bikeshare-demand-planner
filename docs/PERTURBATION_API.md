# Backend Perturbation Validation API (`POST /forecasts/{forecast_id}/perturbations`)

**Audit Finding Remediated:** `EX-02`  
**Implementation:** `src/mobility_demand/api/{schemas,service,routes}.py`, `app/pages/03_Explanation_and_Trust.py`.

---

## 1. Purpose & Architectural Separation

All live counterfactual sensitivity checks now execute strictly inside the FastAPI service tier (`MobilityForecastService.run_perturbations`) rather than fitting `HistGBRForecaster` inside Streamlit UI code.

- **Allowed Origin-Safe Perturbation Inputs:**
  - `lag_168h` / `same_hour_last_week`: Modifies observed historical demand seven days earlier (`t - 168h <= forecast_origin`) and rebuilds all dependent features via `build_features` (for `HistGBR`) or refits/evaluates history-based models (`SeasonalNaiveBaseline`, `ClassicalMSTLArimaForecaster`).
  - `recent_7d_mean`: Scales the trailing 7-day pre-origin window `(origin - 167h .. origin)` cleanly before `forecast_origin` and rebuilds all derived trend/mean features consistently.
  - `holiday`: Tests counterfactual sensitivity to known-ahead holiday schedule flags.
  - `suite`: Executes the model-appropriate full audit suite alongside the requested `shift_pct` live probe.

- **Rejected Target-Day Inputs (HTTP `422 Unprocessable Content`):**
  - Any request specifying `FORBIDDEN_TARGET_OBSERVED_COLUMNS` (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`, `cnt`, `casual`, `registered`), `actual_demand`, `target_weather`, or `target_cnt` raises `LeakageError` immediately.
  - Unrecognized perturbation factors return `422` (`InvalidForecastRequestError`); unknown `forecast_id` returns `404`.

---

## 2. Model-Specific Behavior

| Model (`model_key`) | `lag_168h` / `recent_7d_mean` Execution | `holiday` Counterfactual Behavior | Returned Checks & Honest Labeling |
| --- | --- | --- | --- |
| **`hist_gradient_boosting`** | Mutates pre-origin `history`, rebuilds dependent lags & rolling stats via `build_features`, scores fitted estimator | Toggles `holiday` (`0 <-> 1`, updates `workingday=0` when `holiday=1`) cleanly | Live probe + full `validate_histgbr_perturbations` 4-way suite (`PASS`, `FAIL`, `INCONCLUSIVE`, `INVALID_TEST`). |
| **`seasonal_naive_weekly`** | Mutates pre-origin `history` and calls `SeasonalNaiveBaseline.predict_day` (`1:1` direct lookup shift) | Returns `delta = 0.0` (`no_change`) marked honestly as **`INCONCLUSIVE`** | Lookup probe + holiday insensitivity check explaining why baseline lacks calendar covariates. |
| **`classical_mstl_arima`** | Mutates pre-origin `history` and refits `MSTL(24, 168) + ARIMA(2,0,1)` prior to origin | Returns `delta = 0.0` (`no_change`) marked honestly as **`INCONCLUSIVE`** | Classical refit probe + holiday insensitivity check documenting lack of holiday indicators. |

---

## 3. Sample Request & Response Contract

```json
POST /forecasts/{forecast_id}/perturbations
{
  "factor": "lag_168h",
  "shift_pct": 25.0,
  "target_hour": null
}
```

Returns `PerturbationValidationResponse` containing `live_probe`, summary counts (`passed_checks`, `failed_checks`, `inconclusive_checks`, `invalid_test_checks`), `valid_conclusive_pass_rate`, detailed `results[]`, and `limitation_note`. Verified in `tests/unit/test_api.py::test_ex02_perturbations_across_all_models_and_leakage_guards`.
