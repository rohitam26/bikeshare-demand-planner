# Implementation Log

Concise chronological log of real engineering actions, verification checks, and outcomes.

## 2026-12-05 — Milestone 1: Project Foundation & Git Diagnosis
- Audited `E:\develop\rap-ml-engineering-assignment`: confirmed `docs/assignment/` directory exists without `Bike Share Demand Planner.docx`, and `.git` was not initialized (explaining prior `fatal: not a git repository` error).
- Initialized Git repository on `main` and added `origin` -> `https://github.com/rohitam26/applied-ml-engineering.git`.
- Checked `git ls-remote`: remote currently returns `Repository not found` (logged in `docs/RISK_REGISTER.md` as `RSK-05`; local commits proceed cleanly until remote is created/accessible).
- Configured Python `3.12.16` via `uv`, `pyproject.toml`, `.gitignore`, `.env.example`, GitHub Actions CI, and assignment audit/architecture documentation.
- Verified `uv sync --dev`, `ruff`, `pytest` (2 passed), and `shap.TreeExplainer` compatibility.

## 2026-12-05 — Milestone 2: Data Acquisition, Validation & EDA
- Downloaded official UCI Bike Sharing dataset into `data/raw/` (`hour.csv` SHA-256: `e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f`).
- Implemented immutable `load_hourly_data` and `validate_hourly_dataframe` (`scripts/validate_data.py`), producing `reports/data_validation.json` and `data/sample/hour_sample.csv`.
- Verified `17,379` rows, `0` nulls, `0` duplicates, `165` missing hourly grid timestamps (`670` observed rows in final 28 days `2012-12-04`..`2012-12-31`, with Christmas Day `2012-12-25` included).
- Generated EDA summary (`reports/eda_summary.json`) and 4 diagnostic figures in `reports/figures/` confirming `lag_168h` (`r=0.8762`) > `lag_24h` (`r=0.8192`), sharp working-day commuter peaks (`08:00`, `17:00`, `18:00`), midday non-working peaks (`12:00–14:00`), and +63% YoY growth (`143.8` in 2011 -> `234.7` in 2012).

## 2026-12-05 — Milestone 3: Forecast-Origin Contract & Leakage Prevention
- Implemented `split_final_test_days`, `get_forecast_origin`, and `get_target_day_timestamps` in `src/mobility_demand/forecasting/splits.py`.
- Implemented `assert_forecast_origin_integrity`, `build_known_calendar_frame`, `build_features`, and `build_training_dataset` in `src/mobility_demand/features/`, excluding observed weather (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) and enforcing lags `>= 24h`.
- Verified UCI DC holiday schedule against `hour.csv` with 0 discrepancies.
- Added `docs/leakage_prevention.md`, `tests/unit/test_features.py`, and `tests/leakage/test_leakage_prevention.py` (15 tests passing).

## 2026-12-05 — Milestone 4: Forecasting Models (Models A, B, C)
- Implemented standardized `BaseForecaster` and `ForecastOutput` interface (`src/mobility_demand/models/base.py`).
- Implemented Model A `SeasonalNaiveBaseline` (`t - 168h` with timestamp-indexed fallback and reference metadata).
- Implemented Model B `HistGBRForecaster` (`HistGradientBoostingRegressor` with configurable history window, lags, and training-only background sample).
- Benchmarked 3 classical `statsmodels` formulations on 7 pre-test validation days: `Pure SARIMA(1,0,1)(1,1,1,24)` (`MAE=72.13, 104.52s`), `Harmonic ARIMAX(2,0,1)` (`MAE=62.49, 44.81s`), and `MSTL(24,168)+ARIMA(2,0,1)` (`MAE=56.48, 16.52s`), selecting `ClassicalMSTLArimaForecaster` (`TD-04`).
- Added `tests/unit/test_models.py` (19 tests passing, Ruff clean).
