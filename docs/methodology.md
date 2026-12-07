# Forecasting Methodology — Bike-Share Demand Planner with Explainable Forecasts

## 1. Problem & Operational Horizon

The system predicts hourly aggregate bike rentals (`cnt`) for all 24 hours (`00:00`–`23:00`) of target day $D$ from a single forecast origin:

$$t_0(D) = (D - 1\text{ day})\ 23{:}00{:}00$$

## 2. Dataset & Chronological Partitioning

- **Source:** UCI Bike Sharing Dataset (`hour.csv`, `17,379` rows, `2011-01-01` to `2012-12-31`).
- **Pre-Test Window:** `2011-01-01` through `2012-12-03` (`703` days, `16,709` rows), containing an internal chronological rolling validation split (`2012-11-06` through `2012-12-03`, `28` days) for hyperparameter tuning and residual calibration.
- **Final Untouched Holdout:** Final `28` calendar days (`2012-12-04` through `2012-12-31`, `670` observed rows across `672` hourly slots, including public holiday Christmas Day `2012-12-25`).

## 3. Feature Engineering & Weather Policy

- **Known-in-advance calendar:** Hour, weekday, month, astronomical season, year index, day of year, weekend flag, scheduled DC public holiday flag, working-day flag, and cyclic sine/cosine encodings.
- **Origin-safe historical demand:** Lags $\ge 24\text{h}$ (`lag_24h`, `lag_168h`, `lag_336h`, etc.) and origin-anchored rolling averages/volatility (`same_hour_rolling_mean_4w`, `recent_24h_mean`, `recent_7d_mean`, `recent_28d_mean`, `recent_trend_7d_vs_28d`).
- **Weather exclusion:** Observed target-day weather (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) is excluded from primary features because day-ahead weather forecasts are absent in the UCI dataset.

## 4. Three Compared Modeling Approaches

1. **Model A — Seasonal Naive Baseline (`SeasonalNaiveBaseline`):** Direct lookup of $t - 168\text{h}$ (same hour last week) with deterministic pre-origin fallback for missing historical hours.
2. **Model B — Feature-Based ML (`HistGBRForecaster`):** Histogram-based gradient boosted decision trees (`HistGradientBoostingRegressor`) trained on leakage-free origin-aligned historical days with tuned history length, lag set, and regularization.
3. **Model C — Classical Time-Series Benchmark (`ClassicalMSTLArimaForecaster`):** Multi-seasonal decomposition `MSTL(24, 168)` separating daily (`24h`) and weekly (`168h`) seasonal cycles, paired with `ARIMA(2, 0, 1)` on the deseasonalized trend+remainder component.

## 5. Evaluation & Selection Protocol

- All hyperparameters are tuned strictly on the pre-test validation window (`2012-11-06` to `2012-12-03`).
- All three models are evaluated identically on the untouched 28-day holdout (`2012-12-04` to `2012-12-31`) using **MAE**, **RMSE**, **bias**, segmented day-type/peak/holiday metrics, and **wall-clock CPU runtime** (must complete in $< 10$ minutes).
- Model selection balances accuracy, CPU runtime, stability, interpretability, and forecast-time input integrity.
