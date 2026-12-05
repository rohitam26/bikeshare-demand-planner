# Forecast-Time Contract & Data Leakage Prevention

## 1. Operational Forecast Origin Rule

For any target calendar day $D$ (`00:00` to `23:00`), all 24 hourly predictions are produced from a single **forecast origin**:

$$t_0(D) = D_{\text{00:00}} - 1\text{ hour} = (D - 1\text{ day})\ 23{:}00{:}00$$

Under this contract:
- Only historical observations with $\text{timestamp} \le t_0(D)$ are accessible.
- All 24 predictions ($\hat{y}_{D,0}, \dots, \hat{y}_{D,23}$) are generated jointly from $t_0(D)$.
- Observed demand from earlier hours of day $D$ (e.g., `09:00`) **never** enters features for later hours of day $D$ (e.g., `23:00`).

## 2. Explicit Weather Treatment

The UCI Bike Sharing dataset contains **observed weather** (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) recorded at the target timestamp, **not** archived day-ahead weather forecasts.

- **Primary Models:** All target-day observed weather columns are **structurally excluded** (`FORBIDDEN_TARGET_OBSERVED_COLUMNS`) from feature generation.
- **Limitation:** Unpredicted severe weather shocks on day $D$ cannot be anticipated by primary operational models, increasing forecast variance on storm days. This mirrors genuine operational constraints when no archived NWP weather forecast feed is present.

## 3. Feature Availability Classification

| Group | Features | Availability | Justification |
|---|---|---|---|
| Calendar (discrete) | `hr`, `weekday`, `mnth`, `season`, `yr`, `day_of_year`, `is_weekend`, `holiday`, `workingday` | Known in advance | Deterministic calendar & official holiday schedule |
| Calendar (cyclic) | `hr_sin`, `hr_cos`, `weekday_sin`, `weekday_cos`, `doy_sin`, `doy_cos` | Known in advance | Deterministic trigonometric encoding of time |
| Historical lags | `lag_24h`, `lag_48h`, `lag_72h`, `lag_168h`, `lag_336h` | Derived from history ($\le t_0$) | All lag offsets $\ge 24\text{h}$ satisfy $t - k \le t_0(D)$ for every $t \in D$ |
| Origin rolling stats | `same_hour_rolling_mean_4w`, `same_hour_rolling_std_4w`, `recent_24h_mean`, `recent_24h_std`, `recent_7d_mean`, `recent_28d_mean`, `recent_trend_7d_vs_28d` | Derived from history ($\le t_0$) | Computed strictly over timestamps $\le t_0(D)$ |
| Observed target weather | `temp`, `atemp`, `hum`, `windspeed`, `weathersit` | Unavailable at origin | Excluded to prevent weather oracle leakage |
| Target outcomes | `casual`, `registered`, `cnt` | Evaluation only | Used strictly after predictions are saved |

## 4. Programmatic Safeguards & Adversarial Tests

1. `assert_forecast_origin_integrity` raises `LeakageError` if `history` contains any row past `forecast_origin` or if any target timestamp is `<= forecast_origin`.
2. `FeatureConfig.__post_init__` raises `LeakageError` if any lag $< 24\text{h}$ is configured.
3. Timestamp-indexed dictionary lookups (`demand_by_ts[ts - timedelta(hours=k)]`) prevent positional `.shift()` alignment errors across the `165` missing hourly timestamps in the UCI dataset.
4. Automated adversarial tests in `tests/leakage/test_leakage_prevention.py` verify rejection of target-day rows, future lags, target-day weather columns, same-day mutation invariance, and holdout isolation.
