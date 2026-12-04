# Evaluation & Error Analysis — Untouched 28-Day Rolling Holdout

**Evaluation Script:** `uv run python scripts/run_evaluation.py`  
**Holdout Window:** `2012-12-04` to `2012-12-31` (`28` calendar days, `672` predicted hourly slots, `670` observed ground-truth hours)  
**Refit Protocol:** Daily rolling refit (`refit_every_n_days=1`) strictly using observations `<= forecast_origin` (`(D-1) 23:00:00`)  
**Combined Pipeline Wall Runtime:** `318.73s` (`5.31` minutes, well within `< 600s` CPU budget)

---

## 1. Overall Model Comparison (`reports/model_comparison.csv`)

| Model | Type | MAE | RMSE | Bias | Train Time (s) | Infer Time (s) | Wall Time (s) | Selected |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `hist_gradient_boosting` | Feature-Based ML | **41.11** | **68.28** | **+10.79** | 157.23 | 3.65 | 161.45 | **Yes** |
| `seasonal_naive_weekly` | Baseline | 62.88 | 110.18 | +35.46 | 0.04 | 2.93 | 3.64 | No |
| `classical_mstl_arima` | Classical Time-Series | 67.39 | 101.36 | +40.02 | 97.58 | 0.30 | 98.29 | No |

### Key Takeaways
- **Tuned HistGBR** reduces hourly MAE by **34.6%** (`41.11` vs `62.88`) and RMSE by **38.0%** (`68.28` vs `110.18`) over the seasonal naive baseline.
- **Classical MSTL+ARIMA** improves RMSE over the seasonal naive baseline (`101.36` vs `110.18`) via smoother trend estimation, but trails on MAE (`67.39` vs `62.88`) because univariate decomposition cannot anticipate Christmas Day (`2012-12-25`) or December holiday-week shifts.

---

## 2. Segmented Error Analysis (`reports/evaluation_summary.json`)

| Segment | `hist_gradient_boosting` MAE / RMSE | `seasonal_naive_weekly` MAE / RMSE | `classical_mstl_arima` MAE / RMSE |
|---|---|---|---|
| **Working Days (`n=455`)** | **40.20 / 67.20** | 60.47 / 106.46 | 62.07 / 94.78 |
| **Non-Working Days (`n=215`)** | **43.04 / 70.52** | 67.97 / 117.69 | 78.65 / 114.03 |
| **Peak Hours `08,17,18` (`n=84`)** | **84.17 / 120.57** | 134.58 / 209.93 | 129.24 / 174.14 |
| **Public Holiday (`2012-12-25`, `n=23`)** | **35.34 / 52.78** | 197.35 / 261.49 | 188.67 / 229.87 |
| **Daily Total (`n=28` days)** | **733.95 / 985.66** | 1329.86 / 1885.40 | 1195.48 / 1694.80 |

### Failure Pattern & Holiday Analysis
1. **Christmas Day (`2012-12-25`, `holiday=1`, actual total `1,013` rentals):**
   - `seasonal_naive_weekly` copied Tuesday Dec 18 (`~5,200+` rentals) and erred by `+197.35` rentals/hour.
   - `classical_mstl_arima` predicted `5,293.5` daily rentals (error `4,280.5`).
   - `hist_gradient_boosting` recognized `holiday=1` and `workingday=0`, cutting holiday MAE by **82.1%** to `35.34` rentals/hour.
2. **Highest-Error Days for `hist_gradient_boosting`:**
   - `2012-12-24` (Christmas Eve, actual `920.0` vs predicted `3,133.6`, error `2,213.6`) — calendar encodes Dec 24 as a standard `workingday=1, holiday=0`, even though commuter ridership drops sharply before Christmas.
   - `2012-12-26` (actual `441.0` vs predicted `2,605.8`, error `2,164.8`) and `2012-12-29` (actual `1,341.0` vs predicted `3,446.6`, error `2,105.6`) — unannounced winter weather events (snow/rain) and post-holiday week effects that cannot be foreseen when target-day weather is excluded.

---

## 3. Pre-Test Residual Uncertainty Calibration

- **Calibration Window:** Pre-test validation (`2012-11-06` to `2012-12-03`, `670` rows).
- **In-Calibration Empirical 80% Coverage:** `78.51%` (`0.7851`).
- **Out-of-Sample 28-Day Test Empirical 80% Coverage (`670` observed hours):** **`86.42%`** (`0.8642`), mean interval width **`159.36`** rentals/hr.
- **Limitation:** Empirical residual quantiles calibrated on November (`2012-11`) are slightly wider than December's overall MAE (`56.14` vs `41.11`), yielding conservative 86.4% out-of-sample coverage overall while still under-covering extreme winter storms or unflagged holiday-eve days (`Dec 24`, `Dec 26`).

---

## 4. Operational Model Selection Rationale

`hist_gradient_boosting` (`TUNE-C4`) is selected as the primary application model because it achieves:
1. Lowest MAE (`41.11`) and RMSE (`68.28`) across every segmented slice (working days, weekends, commute peaks, and holidays).
2. Fast single-day live inference (`< 0.15s` per day; `3.65s` across 28 days) and full 28-day daily-refit evaluation in `161.45s`.
3. Exact, additive TreeSHAP attributions reconciling to `< 1e-2` without future leakage.
