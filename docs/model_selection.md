# Model Selection & Trade-Off Analysis

## 1. Approaches Compared on Untouched 28-Day Holdout (`2012-12-04` to `2012-12-31`)

| Model | Type | Test MAE | Test RMSE | Holiday MAE (`2012-12-25`) | Wall Time (s) | Selected |
|---|---|---:|---:|---:|---:|:---:|
| **`hist_gradient_boosting` (`TUNE-R5`)** | Feature-Based ML | **39.92** | **65.41** | **22.86** | 93.91 | **Yes** |
| `seasonal_naive_weekly` | Seasonal Baseline (`t-168h`) | 62.88 | 110.18 | 197.35 | 1.54 | No |
| `classical_mstl_arima` | Classical `MSTL(24,168)+ARIMA(2,0,1)` | 67.39 | 101.36 | 188.67 | 48.82 | No |

## 2. Classical Time-Series Screening (Pre-Test 7 Days)
- `Pure SARIMA(1,0,1)(1,1,1,24)`: MAE `72.13`, RMSE `106.33`, `104.52s` (rejected: ~420s projected runtime, convergence warnings, misses 168h weekly cycle).
- `Dynamic Harmonic ARIMAX(2,0,1)`: MAE `62.49`, RMSE `86.61`, `44.81s` (rejected: slower state-space MLE).
- `MSTL(24,168) + ARIMA(2,0,1)`: MAE `56.48`, RMSE `76.10`, `16.52s` (retained as Model C).

## 3. Why `hist_gradient_boosting` (`TUNE-R5`) Was Selected
1. **Superior Accuracy Across Every Slice:** `-36.5%` MAE and `-40.6%` RMSE vs. Seasonal Naive Baseline, and `-40.8%` MAE vs. Classical MSTL+ARIMA.
2. **Holiday Adaptability:** Cuts Christmas Day (`2012-12-25`) hourly MAE by **88.4%** (`22.86` vs `197.35`) by conditioning on known-ahead `holiday` and `workingday` indicators with 150d causal recency weighting.
3. **Operational Speed:** Single-day live inference takes `< 0.15s` (`2.19s` across 28 days); full 28-day daily-refit evaluation (`93.91s`) plus pre-test calibration across all 3 models (`234.97s` total) finishes well within the `600s` CPU budget.
4. **Model-Faithful Explainability:** Supports exact `TreeSHAP` decomposition (`reconciliation_abs_error = 1.819e-12 <= 1e-10`).
5. **Pre-Test Calibrated Uncertainty:** Achieves `89.85%` out-of-sample 80% empirical coverage (`mean width = 160.19` rentals/hr) on the 28-day test period.
