# Drift & Model Health Monitoring Design

## 1. Motivation
Observed bike-share ridership exhibits strong non-stationarity (`+63%` growth from 2011 mean `143.8/hr` to 2012 mean `234.7/hr`), seasonal regime transitions (pre-test mean normalized temperature `0.5041` vs. December test mean `0.3184`; adversarial 5-fold ROC-AUC = `1.0` between pre-test and holdout), and sensitivity to unmodeled target-day weather (`weathersit=3` holdout MAE `95.30` with `+90.50` bias). Production deployment therefore requires continuous monitoring of feature distribution shift, target regime shift, calibration drift, and data ingestion gaps.

## 2. Monitoring Signals & Thresholds

| Signal Category | Metric / Quantity Tracked | Reference Window | Alert Threshold (Recommended) | Operational Action |
|---|---|---|---|---|
| **Ingestion Completeness** | Missing hourly timestamps per rolling 7d (`168` expected slots) | Historical baseline (`~0.9%`, `165 / 17,544` gaps) | `> 3` missing hours in 24h or missing `23:00` origin hour | Trigger ingestion alert; apply deterministic fallback lags & flag forecast degraded |
| **Forecast-Time Feature Drift** | Population Stability Index (PSI) on `recent_7d_mean`, `recent_28d_mean`, `lag_168h` | Trailing 90-day pre-origin distribution | `PSI >= 0.20` (moderate) / `>= 0.30` (severe) | Verify ridership regime change or station sensor outage |
| **Demand Regime Shift** | 7-day rolling mean `cnt` ratio vs. 365-day prior week (`recent_trend_7d_vs_28d`) | Trailing 365-day rolling baseline | `|ratio| > 25%` sustained over 3 days | Inspect city events/weather disruption; retain 365d refit cadence |
| **Point Error Drift** | 14-day rolling MAE & Bias (`actual - predicted`) on completed days | Pre-test calibration baseline (`MAE = 56.14`, test `MAE = 41.11`) | `14d MAE > 65.0` or `|bias| > 20.0` rentals/hr | Audit post-hoc `weathersit`; trigger out-of-cycle hyperparameter & window review |
| **Uncertainty Calibration Drift** | 28-day empirical 80% interval coverage | Target `80%` (`78.51%` pre-test, `86.42%` holdout) | `< 70%` or `> 92%` coverage over 28 days | Recalibrate `ResidualCalibrator` quantiles on updated rolling residuals |
| **Explanation Stability** | Perturbation validation pass rate & TreeSHAP rank consistency | `reports/explanation_validation.json` | Conclusive pass rate drops below `55%` or calendar holiday checks fail (`< 100%`) | Re-run `run_explanation_validation.py` before releasing model updates |

## 3. Automated Retraining & Fallback Policy
- **Scheduled Retraining:** Daily refit at `t0 = (D - 1) 23:00:00` over the trailing `365`-day window (`fit ~3-4s` for `HistGBRForecaster`) automatically adapts to gradual growth, seasonal shifts, and recent week-to-week trends.
- **Unusual-Day & Weather Handling:** Known future anomalies (public holidays, extreme recent 7d-vs-28d shifts) automatically surface `"High Uncertainty"` or `"Elevated Uncertainty"` advisories via `ResidualCalibrator`. Once weather forecast feeds are integrated, add predicted `weathersit` and `temp` under strict `KNOWN_AT_ORIGIN_FORECAST` versioning rather than mixing observed post-hoc weather.
- **Fallback Chain:** If `HistGBRForecaster` fails schema/integrity validation or exceeds latency SLAs, fail back cleanly to `SeasonalNaiveBaseline` (`t - 168h`, `<0.1s/day` execution) so dispatchers always receive deterministic baseline staffing curves.
