# Evaluation & Error Analysis — Untouched 28-Day Rolling Holdout

**Evaluation Script:** `uv run python scripts/run_evaluation.py`

**Runtime Context:** `Python 3.12.16`, `Windows-10-10.0.19045-SP0 Intel64 Family 6 Model 142 Stepping 12, GenuineIntel`

**Holdout Window:** `2012-12-04` to `2012-12-31` (`28` calendar days, `672` predicted hourly slots, `670` observed ground-truth hours)  
**Refit Protocol:** Daily rolling refit (`refit_every_n_days=1`) strictly using observations `<= forecast_origin` (`(D-1) 23:00:00`)  
**Combined Pipeline Wall Runtime:** `234.97s` (`3.92` minutes across pre-test calibration for all 3 models + 28d rolling evaluation, well within `< 600s` CPU budget)

---

## 1. Overall Model Comparison (`reports/model_comparison.csv`)

| Model | Type | MAE | RMSE | Bias | Train Time (s) | Infer Time (s) | Wall Time (s) | Selected |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `hist_gradient_boosting` (`TUNE-R5`) | Feature-Based ML | **39.92** | **65.41** | **+7.08** | 91.41 | 2.19 | 93.91 | **Yes** |
| `seasonal_naive_weekly` | Baseline | 62.88 | 110.18 | +35.46 | 0.01 | 1.19 | 1.54 | No |
| `classical_mstl_arima` | Classical Time-Series | 67.39 | 101.36 | +40.02 | 48.41 | 0.18 | 48.82 | No |

### Key Takeaways
- **Tuned HistGBR (`TUNE-R5` with 150d causal recency weighting)** reduces hourly MAE by **36.5%** (`39.92` vs `62.88`) and RMSE by **40.6%** (`65.41` vs `110.18`) over the seasonal naive baseline, while cutting mean positive bias by `34.4%` (`+10.79 -> +7.08`).
- **Classical MSTL+ARIMA** improves RMSE over the seasonal naive baseline (`101.36` vs `110.18`) via smoother trend estimation, but trails on MAE (`67.39` vs `62.88`) because univariate decomposition cannot anticipate Christmas Day (`2012-12-25`) or December holiday-week shifts.

---

## 2. Segmented Error Analysis (`reports/evaluation_summary.json`)

| Segment | `hist_gradient_boosting` MAE / RMSE | `seasonal_naive_weekly` MAE / RMSE | `classical_mstl_arima` MAE / RMSE |
|---|---|---|---|
| **Working Days (`n=455`)** | **39.72 / 65.39** | 60.47 / 106.46 | 62.07 / 94.78 |
| **Non-Working Days (`n=215`)** | **40.36 / 65.43** | 67.97 / 117.69 | 78.65 / 114.03 |
| **Peak Hours `08,17,18` (`n=84`)** | **79.88 / 113.73** | 134.58 / 209.93 | 129.24 / 174.14 |
| **Public Holiday (`2012-12-25`, `n=23`)** | **22.86 / 37.70** | 197.35 / 261.49 | 188.67 / 229.87 |
| **Daily Total (`n=28` days)** | **699.89 / 925.38** | 1329.86 / 1885.40 | 1195.48 / 1694.80 |

### Failure Pattern & Holiday Analysis
1. **Christmas Day (`2012-12-25`, `holiday=1`, actual total `1,013` rentals):**
   - `seasonal_naive_weekly` copied Tuesday Dec 18 (`~5,200+` rentals) and erred by `+197.35` rentals/hour.
   - `classical_mstl_arima` predicted `5,293.5` daily rentals (error `4,280.5`).
   - `hist_gradient_boosting` recognized `holiday=1` and `workingday=0`, cutting holiday MAE by **88.4%** to `22.86` rentals/hour (`1,163.4` predicted vs `1,013.0` actual).
2. **Highest-Error Days for `hist_gradient_boosting`:**
   - `2012-12-24` (Christmas Eve, actual `920.0` vs predicted `3,402.0`, abs error `2,482.0`) — calendar encodes Dec 24 as a standard `workingday=1, holiday=0`, even though commuter ridership drops sharply before Christmas.
   - `2012-12-26` (actual `441.0` vs predicted `1,893.9`, abs error `1,452.9`) and `2012-12-29` (actual `1,341.0` vs predicted `2,857.5`, abs error `1,516.5`) — unannounced winter weather events (snow/rain) and post-holiday week effects that cannot be foreseen when target-day weather is excluded.

---

## 3. Pre-Test Residual Uncertainty Calibration (Per-Model)

- **Calibration Window:** Pre-test validation (`2012-11-06` to `2012-12-03`, `670` rows) fitted independently per model family (`artifacts/evaluation/calibrators/`).
- **`hist_gradient_boosting`:** `78.51%` in-calibration coverage | **`89.85%`** out-of-sample holdout 80% coverage, mean interval width **`160.19`** rentals/hr.
- **`seasonal_naive_weekly`:** `78.66%` in-calibration coverage | `84.93%` out-of-sample holdout 80% coverage, mean interval width `236.77` rentals/hr.
- **`classical_mstl_arima`:** `78.66%` in-calibration coverage | `77.31%` out-of-sample holdout 80% coverage, mean interval width `191.13` rentals/hr.
- **Limitation:** Empirical residual quantiles calibrated on November (`2012-11`) reflect late-autumn spread (`53.84` vs `39.92` MAE), yielding conservative overall holdout coverage while still under-covering extreme winter storms or unflagged holiday-eve days (`Dec 24`, `Dec 26`).

---

## 4. Operational Model Selection Rationale

`hist_gradient_boosting` (`TUNE-R5`) is selected as the primary application model because it achieves:
1. Lowest MAE (`39.92`) and RMSE (`65.41`) across every segmented slice (working days, weekends, commute peaks, and holidays).
2. Fast single-day live inference (`< 0.15s` per day; `2.19s` across 28 days) and full 28-day daily-refit evaluation in `93.91s`.
3. Exact, additive TreeSHAP attributions (`1.819e-12 <= 1e-10`) without future leakage.
