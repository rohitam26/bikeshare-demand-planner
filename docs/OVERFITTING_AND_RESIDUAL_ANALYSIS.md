# Overfitting & Residual Diagnostic Analysis

This audit evaluates generalization gaps and segmented error behavior for the baseline production configuration (`hist_gradient_boosting`, `TUNE-C4`, `history_days=365`, `lags=[24, 168, 336]` + origin-safe rolling statistics) based on `reports/advanced_experiments/residual_analysis.json`.

## 1. Generalization & Train-vs-Validation Gap
Measured on the final pre-test validation fold (`2012-11-06` to `2012-12-03`, `n=670` validation hours; trailing `365`-day training sample at origin `2012-11-05 23:00:00`, `n=8,710` training hours):

| Split | MAE (rentals/hr) | RMSE (rentals/hr) | Observations |
|---|---:|---:|---:|
| **In-Sample Training (`365d`)** | `21.5514` | `32.6102` | `8,710` |
| **Chronological Validation (`Nov–Dec 2012`)** | `56.1364` | `89.8529` | `670` |
| **Train–Val Gap** | **`+34.5850`** | **`+57.2427`** | — |

**Assessment:** While `max_leaf_nodes=31`, `min_samples_leaf=20`, and `l2_regularization=0.5` prevent extreme leaf memorization, the seasonal cooling transition from late-summer/autumn training (`temp=0.5041` pre-test mean) into November–December (including Thanksgiving holiday week) produces an expected generalization gap when target-day weather is structurally withheld. On the untouched 28-day December test window (`2012-12-04` to `2012-12-31`), daily rolling refitting achieves `MAE = 41.1099` / `RMSE = 68.2840`, confirming no catastrophic overfitting.

## 2. Segmented Test Error Analysis (`2012-12-04` to `2012-12-31`, `n=670`)

### A. By Target Hour / Forecast Horizon (`by_hour`, `hr = horizon - 1`)
Errors scale smoothly with expected hourly volume and commute volatility:
- **Overnight troughs (`hr 03–05`, horizon `+4h..+6h`):** MAE `3.35` (`hr 04`) to `6.54` (`hr 05`).
- **Morning commute (`hr 08`, horizon `+9h`):** MAE `77.99`, RMSE `121.07`, mean bias `+38.19` (`60.71%` overprediction rate).
- **Midday plateau (`hr 12–16`):** MAE `62.10` (`hr 12`) to `71.35` (`hr 14`).
- **Evening commute (`hr 17–18`, horizon `+18h..+19h`):** MAE `85.54` (`hr 17`, RMSE `121.86`, bias `+35.13`) and MAE `88.99` (`hr 18`, RMSE `118.77`, bias `+36.92`).
- **Late evening (`hr 22–23`):** MAE `24.90` (`hr 22`) and `20.19` (`hr 23`).

### B. By Post-Hoc Observed Weather Severity (`by_observed_weathersit_posthoc`)
Evaluated strictly *after* forecasts were emitted:
- **Clear / Few Clouds (`weathersit = 1`):** MAE `33.58`
- **Mist / Cloudy (`weathersit = 2`):** MAE `36.24`
- **Light Snow / Light Rain (`weathersit = 3`):** **MAE `95.30`**, **mean bias `+90.50`**, **`84.06%` overprediction rate**

**Root Cause:** Because observed target-day weather is rightly forbidden at forecast origin $t_0 = (D - 1)\ 23{:}00{:}00$, unpredicted December rain/snowstorms cause the model to predict normal seasonal commuter volume, generating systematic positive overprediction bias.

### C. By Demand Regime (`by_demand_regime`) & Calendar Flags
- **High Demand (`actual >= q75`):** MAE `53.03`, mean bias `-14.03`, **`64.06%` underprediction rate** (mild regression-to-the-mean shrinkage on peak surges).
- **Low Demand (`actual <= q25`):** MAE `26.66`, mean bias `+22.61`, **`62.44%` overprediction rate**.
- **Calendar Split:** `workingday=0` MAE `43.04` vs `workingday=1` MAE `40.20`; `holiday=1` (`2012-12-25` Christmas) MAE `35.34` vs `holiday=0` MAE `41.32`.

### D. Largest Individual Holdout Failures (`top_10_largest_test_errors`)
The top three largest single-hour absolute errors in the entire 28-day test set occur on **Christmas Eve (`2012-12-24`)**:
- `2012-12-24 17:00`: absolute error `405.42`
- `2012-12-24 08:00`: absolute error `394.92`
- `2012-12-24 18:00`: absolute error `369.32`

**Diagnosis:** In the UCI calendar, `2012-12-24` is labeled `workingday = 1, holiday = 0`, even though offices close early and commute behavior drops sharply like a holiday. Adding a leak-free holiday-proximity feature (`is_pre_holiday` / Christmas Eve & New Year's Eve indicator) is directly tested in Phase 3 (`EXP-33-CAL`).
