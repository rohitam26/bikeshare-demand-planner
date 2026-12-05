# Data Quality & Leakage Audit

## 1. Dataset Provenance & Integrity Checks
- **Source:** UCI Bike Sharing Dataset (`data/raw/hour.csv`, Fanaee-T 2013)
- **Immutable File SHA-256:** `e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f`
- **Validation Command:** `uv run python scripts/validate_data.py` -> outputs `reports/data_validation.json`

| Check | Result | Details |
|---|---|---|
| Row & Column Count | **PASS** | `17,379` rows, `18` columns (`2011-01-01 00:00:00` to `2012-12-31 23:00:00`) |
| Missing Values | **PASS** | `0` missing cell values across all columns |
| Duplicates & Ordering | **PASS** | `0` duplicate rows, `0` duplicate timestamps, strictly chronological |
| Hourly Grid Gaps | **DOCUMENTED** | `165` missing hourly timestamps out of `17,544` expected slots (`2` in final 28d test: `2012-12-24` & `2012-12-25` -> `670` observed / `672` slots) |
| Count Consistency | **PASS** | `0` negative demand rows; `0` rows where `casual + registered != cnt` |
| Categorical Ranges | **PASS** | `0` invalid category codes |
| Target Distribution (`cnt`) | **VERIFIED** | `min=1`, `q25=40`, `median=142`, `mean=189.46`, `q75=281`, `max=977`, `std=181.39` |

## 2. Outlier & Anomaly Verification (`reports/advanced_experiments/data_quality_outliers.json`)
Extreme highs and lows were audited rather than dropped:
- **Peak Demand (`943..977` rentals/hr):** All top-10 hourly observations occur on working weekdays (`workingday=1`) during evening rush hours (`hr=17..18`) in summer/fall 2012, reflecting genuine peak commuter throughput.
- **Trough Days:** Lowest daily totals correspond to documented weather/operational disruptions:
  - `2012-10-29` (`cnt=22` total for the day): Hurricane Sandy shutdown in Washington, D.C.
  - `2012-12-26` (`cnt=441`): post-Christmas winter storm.
  - `2011-01-26` (`cnt=506`, `weathersit=4`): severe snowstorm.
- **Engineering Decision:** Retaining genuine extremes and never fabricating the `165` missing hours preserves honest operational risk quantification and avoids biased evaluation. Missing-timestamp lags apply deterministic pre-origin fallbacks inside `src/mobility_demand/features/builder.py`.

## 3. Chronological Regime Shift & Adversarial Validation (`reports/advanced_experiments/adversarial_validation.json`)
- **Adversarial Classifier Setup:** `HistGradientBoostingClassifier` trained with 5-fold cross-validation to distinguish pre-test origins (`n=16,385`) from the 28-day holdout (`n=670`) using strictly forecast-origin features (`X_all`, zero target `cnt`, zero target-day observed weather).
- **Result & Leakage Confirmation:** 5-fold ROC-AUC = `1.0000`, driven overwhelmingly by calendar progression (`day_of_year` importance `0.48644`, `yr` `0.00998`, `doy_sin` `0.00013`) because the final 28-day block occupies consecutive December 2012 dates (`2012-12-04` to `2012-12-31`, `yr=1`, `day_of_year >= 339`). This reflects **expected chronological block separability and temporal regime shift rather than any target leakage**.
- **Observed Post-Hoc Weather Shift:** Mean normalized temperature drops from `0.5041` (pre-test) to `0.3184` (December holdout), and mean severity code `weathersit` worsens from `1.4164` to `1.6478`.
- **Implication:** Using an expanding 2-year window mixes lower 2011 baseline demand (`143.8/hr` mean) with higher 2012 ridership (`234.7/hr`, `+63%` growth). A rolling `365`-day window mitigates multi-year trend drift while capturing full seasonal variation, without needing future-date extrapolation tricks that leak holdout timing.

## 4. Target-Forecast-Time Leakage Safeguards
- **Single Daily Forecast Origin:** $t_0(D) = (D - 1)\ 23{:}00{:}00$ in `src/mobility_demand/features/contract.py`.
- **Forbidden Target Columns:** `FORBIDDEN_TARGET_OBSERVED_COLUMNS` (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`, `casual`, `registered`, `cnt`) are structurally excluded on target day $D$.
- **Minimum Demand Lag:** `lag >= 24h` (`lag_24h`, `lag_48h`, `lag_72h`, `lag_168h`, `lag_336h`) plus strictly pre-origin rolling summaries (`same_hour_rolling_mean_4w`, `same_hour_rolling_std_4w`, `recent_24h_mean`, `recent_24h_std`, `recent_7d_mean`, `recent_28d_mean`, `recent_trend_7d_vs_28d`).
- **Automated Verification:** `tests/leakage/test_leakage_prevention.py` programmatically verifies target `cnt` mutation invariance, post-origin slice rejection, and sub-24h lag rejection across all model families.
