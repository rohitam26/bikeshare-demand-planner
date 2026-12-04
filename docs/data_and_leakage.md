# Data Engineering & Leakage Prevention Policy

## 1. Dataset Source & Provenance
- **Dataset:** UCI Bike Sharing Dataset (`hour.csv`), Fanaee-T & Gama (2013), `https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset`.
- **Span & Shape:** `17,379` rows, `2011-01-01 00:00:00` to `2012-12-31 23:00:00` (`731` calendar dates).
- **Integrity (`reports/data_validation.json`):** `0` missing column values, `0` duplicate rows, `0` duplicate timestamps, strictly chronological, `165` missing hourly grid timestamps (`2` in the final 28-day test window on `2012-12-24` and `2012-12-25`, leaving `670` observed test hours across `672` slots). Missing counts are never fabricated.

## 2. Chronological Splits
- **Untouched 28-Day Holdout:** `2012-12-04` to `2012-12-31` (`28` calendar days, `670` observed rows).
- **Pre-Test History:** `2011-01-01` to `2012-12-03` (`703` calendar days, `16,709` rows).
- **Chronological Validation Split (Pre-Test):** `2012-11-06` to `2012-12-03` (`28` days) used exclusively for hyperparameter tuning and residual uncertainty calibration.

## 3. Forecast-Origin Contract & Weather Policy
- Every 24-hour forecast for target day $D$ is computed from a single forecast origin $t_0(D) = (D - 1)\ 23{:}00{:}00$.
- `assert_forecast_origin_integrity` raises `LeakageError` if any history row exceeds $t_0(D)$ or any target timestamp is $\le t_0(D)$.
- **Weather Policy:** Observed target-day weather (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) and target components (`casual`, `registered`, `cnt`) are structurally excluded (`FORBIDDEN_TARGET_OBSERVED_COLUMNS`).
- See [`docs/leakage_prevention.md`](leakage_prevention.md) for the complete feature-level availability table.
