# Implementation Log

Concise chronological log of real engineering actions, verification checks, and outcomes.

## 2026-12-05 — Milestone 1: Project Foundation & Git Diagnosis
- Audited `E:\develop\rap-ml-engineering-assignment`: confirmed `docs/assignment/` directory exists without `Bike Share Demand Planner.docx`, and `.git` was not initialized (explaining prior `fatal: not a git repository` error).
- Initialized Git repository on `main` and configured `origin` (initially intended as `rohitam26/applied-ml-engineering.git`, later updated to private `https://github.com/rohitam26/mobility-demand-modeling-system.git` once created).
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

## 2026-12-05 — Milestone 5–7: Tuning, Rolling Evaluation, Explainability, Uncertainty & Dashboard
- Executed 14 chronological pre-test tuning runs (`scripts/run_tuning.py`), selecting `TUNE-C4` (`history_days=365`, `lags=[24, 168, 336] + rolling`, `lr=0.10`, `max_iter=150`, `max_leaf_nodes=31`, `l2=0.5`; val MAE `56.1364`).
- Optimized `build_training_dataset` from $O(D \cdot N)$ to $O(N)$ causal grid construction (`365d` fit time `4.15s`), verified identical to `build_features`.
- Executed untouched 28-day rolling evaluation (`scripts/run_evaluation.py`) in `318.73s` (`< 600s` budget):
  - `hist_gradient_boosting`: MAE `41.11`, RMSE `68.28`, Holiday MAE `35.34`, wall `161.45s` (Selected).
  - `seasonal_naive_weekly`: MAE `62.88`, RMSE `110.18`, Holiday MAE `197.35`, wall `3.64s`.
  - `classical_mstl_arima`: MAE `67.39`, RMSE `101.36`, Holiday MAE `188.67`, wall `98.29s`.
- Implemented TreeSHAP + baseline + classical explainability, perturbation validation (`13/27` checks reported honestly), pre-test residual calibration (`78.51%` in-calibration coverage), aggregate operational recommendations, and the 4-view Streamlit dashboard.
- Verified `ruff check .`, `ruff format --check .`, and `pytest` (`28 passed in 47.85s`, including Streamlit `AppTest`).

## 2026-12-05 — Final Audit Hardening, Out-of-Sample Coverage & Dashboard Polish
- Added `ResidualCalibrator.evaluate_interval_coverage`, measuring **`86.42%` out-of-sample 80% empirical coverage** (`mean width = 159.36` rentals/hr across `670` test hours) and persisted it to `reports/evaluation_summary.json`.
- Upgraded Streamlit dashboard to 3 streamlined pages: `Home.py` (Forecast Explorer with Expected Peak Hour KPI + `2013-01-01` future-date demo with no fabricated actuals), `01_Model_Laboratory.py` (with Runtime vs. Accuracy trade-off chart & classical screening notes), and `02_Explanation_and_Trust.py` (with out-of-sample coverage & feature availability catalog).
- Hardened CI (`.github/workflows/ci.yml` with `permissions: contents: read`), added MIT `LICENSE`, `scripts/security_audit.py`, `docs/security_checklist.md`, `docs/data_and_leakage.md`, `docs/model_selection.md`, and `docs/implementation_checklist.md`.
- Expanded adversarial tests for target-day `cnt` mutation invariance across all 3 models, year-boundary rollover (`2012-12-31` -> `2013-01-01`), and future-date rendering.

## 2026-12-05 — Final Submission Readiness Audit & Remediation
- Remediated explanation validation (`src/mobility_demand/explainability/validation.py`) to separate SHAP attribution from counterfactual sensitivity, rebuild dependent lags/rolling stats via `build_features` for history-consistent perturbations, and classify outcomes into `PASS` (`14`), `FAIL` (`8`), `INCONCLUSIVE` (`1`), and `INVALID_TEST` (`4`) (`63.6%` valid conclusive pass rate).
- Executed fresh 28-day CPU evaluation (`scripts/run_evaluation.py`): **`199.46s` (`3.32 min`)** total wall runtime (`hist_gradient_boosting` `94.81s`, `seasonal_naive_weekly` `2.00s`, `classical_mstl_arima` `65.65s`); independently recalculated MAE/RMSE and `86.42%` out-of-sample 80% coverage from `test_predictions_28d.parquet`.
- Polished Model Laboratory scatter chart label placement and captured + visually verified 3 live Streamlit screenshots (`reports/screenshots/*.png`).

## 2026-12-05 — Advanced ML Experiments & Production Readiness Audit
- Diagnosed remote GitHub push blocker via `GIT_TRACE_PACKET=1 git ls-remote origin`: remote empty repository (`rohitam26/mobility-demand-modeling-system.git`) advertises `object-format=sha256` whereas local history uses `sha1` (preserved intact without history rewrite).
- Executed Phase 3.1 & 3.2 diagnostics (`scripts/run_adversarial_and_residual_analysis.py`): quantified 5-fold adversarial ROC-AUC (`1.0`), pre-test vs. December weather shift (`temp 0.5041 -> 0.3184`), train-vs-validation gap (`21.55` vs `56.14` MAE), genuine outlier events (Hurricane Sandy `2012-10-29 cnt=22`, summer/fall `workingday=1` peaks `943..977`), and segmented holdout residuals (`weathersit=3` MAE `95.30`, `2012-12-24` anomalies).
- Executed Phase 3.3–3.6 multi-fold chronological experiments (`scripts/run_advanced_experiments.py`, 8 runs across Fold 1 & Fold 2); scientifically retained `hist_gradient_boosting (TUNE-C4)` unchanged over calendar interactions, origin-lagged weather, Stage-2 Ridge residual correction, peak sample weighting, `q=0.60` quantile loss, and equal/simplex-optimized multi-model blends.
- Added ML readiness audit suite (`docs/ADVANCED_MODEL_IMPROVEMENTS.md`, `docs/DATA_QUALITY_AUDIT.md`, `docs/OVERFITTING_AND_RESIDUAL_ANALYSIS.md`, `docs/REPRODUCIBILITY.md`, `docs/DRIFT_MONITORING.md`, `docs/OPERATIONAL_READINESS.md`, `docs/ADDITIONAL_ML_CHECKLIST.md`) and updated `README.md`.

## 2026-12-05 — Final Submission Freeze Audit
- Verified `21.5514` training MAE (`RMSE 32.6102`) in `scripts/run_adversarial_and_residual_analysis.py` is strictly in-sample training fit on the single `365`-day window at origin `2012-11-05 23:00` (not out-of-fold), distinct from chronological out-of-sample validation (`56.14` MAE) and strict daily-refit holdout (`41.11` MAE); clarified documentation to eliminate any misleading overfitting claims.
- Verified adversarial validation `ROC-AUC = 1.0` uses strictly forecast-origin features (`X_all`, zero target/weather leakage) and reflects deterministic temporal separation of the final consecutive 28-day block (`yr=1`, `day_of_year >= 339`) plus seasonal cooling (`temp 0.5041 -> 0.3184`).
- Re-verified `origin` (`git push --dry-run origin main`, `GIT_TRACE_PACKET=1 git ls-remote origin`) remains blocked by remote `object-format=sha256` vs. local `sha1`; kept local history intact, updated `docs/RISK_REGISTER.md`, and confirmed demo video link remains pending in `README.md`.
