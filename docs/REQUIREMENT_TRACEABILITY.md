# Requirement Traceability Matrix

Status definitions:
- `NOT_STARTED`: Work has not begun.
- `IN_PROGRESS`: Implementation or documentation is underway.
- `IMPLEMENTED`: Code/artifact exists, pending automated verification.
- `VERIFIED`: Tested and verified with recorded evidence.
- `BLOCKED`: External dependency/blocker prevents completion.

| ID | Category | Requirement | Implementation Plan / Module | Test / Validation Method | Evidence | Status |
|---|---|---|---|---|---|---|
| REQ-01 | Data | Acquire UCI Bike Sharing hourly dataset without modifying raw data | `scripts/download_data.py`, `src/mobility_demand/data/loader.py`, `data/raw/` | Schema & hash/row-count check | `hour.csv` SHA-256 verified (`17,379` rows) | `VERIFIED` |
| REQ-02 | Data | Validate schema, types, missing values, duplicates, chronological order, timestamp continuity | `scripts/validate_data.py`, `src/mobility_demand/data/validation.py` | Unit tests + `reports/data_validation.json` | `reports/data_validation.json`, 4 unit tests passed | `VERIFIED` |
| REQ-03 | Data | Perform time-series EDA (hourly, weekday/weekend, season, holiday, peaks, autocorrelation) | `scripts/run_eda.py`, `reports/figures/` | Generated plots & summary JSON | `reports/eda_summary.json`, 4 EDA PNGs | `VERIFIED` |
| REQ-04 | Leakage | Reserve final 28 complete days as untouched holdout test period | `src/mobility_demand/forecasting/splits.py` | Chronological split & holdout boundary tests | 28-day holdout `2012-12-04..2012-12-31` verified | `VERIFIED` |
| REQ-05 | Leakage | Rolling daily forecast origin before target day begins; all 24h predicted from single origin | `src/mobility_demand/features/contract.py`, `builder.py` | Adversarial leakage tests (`tests/leakage/`) | 5 adversarial leakage tests passed | `VERIFIED` |
| REQ-06 | Leakage | Exclude target-day observed weather from primary forecast features | `src/mobility_demand/features/contract.py`, `builder.py` | Leakage test asserting weather columns rejected | Weather mutation & exclusion tests passed | `VERIFIED` |
| REQ-07 | Model A | Implement seasonal naive baseline (`t - 168h`) with documented fallback & explanation | `src/mobility_demand/models/baseline.py`, `explainability/baseline_explanation.py` | Unit + backtest + explanation tests | MAE `62.88` / RMSE `110.18`; tests passed | `VERIFIED` |
| REQ-08 | Model B | Implement feature-based ML model (`HistGradientBoostingRegressor`) with forecast-origin-safe features | `src/mobility_demand/models/gradient_boosting.py`, `features/` | Unit + rolling backtest tests | MAE `41.11` / RMSE `68.28`; tests passed | `VERIFIED` |
| REQ-09 | Model C | Implement classical time-series model (SARIMA / justified classical benchmark) | `src/mobility_demand/models/classical_forecaster.py` | Convergence, origin-safety, & runtime tests | `MSTL(24,168)+ARIMA(2,0,1)` MAE `67.39` / `65.65s` | `VERIFIED` |
| REQ-10 | Tuning | Tune at least 3 settings (history length, lag config, tree complexity) on pre-test validation only | `scripts/run_tuning.py`, `experiments/results/` | Pre-test rolling validation (`2012-11-06..2012-12-03`) | `tuning_experiments.csv` (14 runs, `TUNE-C4` winner) | `VERIFIED` |
| REQ-11 | Evaluation | Evaluate all 3 models on identical 28-day test timestamps using MAE, RMSE, and runtime (<10 min CPU) | `scripts/run_evaluation.py`, `src/mobility_demand/evaluation/` | Measured wall-clock runtime + `reports/model_comparison.csv` | Fresh `199.46s` (`< 600s`); all 3 models compared | `VERIFIED` |
| REQ-12 | Selection | Select final operational model based on accuracy, runtime, complexity, explainability | `docs/EVALUATION.md`, `reports/evaluation_summary.json` | Documented multi-criteria comparison | `hist_gradient_boosting` selected | `VERIFIED` |
| REQ-13 | Explainability | Model-faithful daily + top-3 peak-hour explanations with quantified grouped contributions | `src/mobility_demand/explainability/` | Additive reconciliation & model-switch tests | Reconciliation `< 1e-2`; model-switch verified | `VERIFIED` |
| REQ-14 | Explainability | Plain-language operator text with zero raw technical identifiers (`hum`, `cnt`, `lag_168`, etc.) | `src/mobility_demand/explainability/natural_language.py` | Regex/term-leakage tests on rendered strings | `assert_no_technical_jargon` tests passed | `VERIFIED` |
| REQ-15 | Explainability | Perturbation-based explanation validation checks & persisted report | `src/mobility_demand/explainability/validation.py`, `reports/explanation_validation.json` | `tests/explainability/` + `scripts/run_explanation_validation.py` | `14 PASS, 8 FAIL, 1 INCONCLUSIVE, 4 INVALID_TEST` (`63.6%` valid conclusive) | `VERIFIED` |
| REQ-16 | Uncertainty | Pre-test residual calibration & forecast-time-only unusual-day warnings (e.g., holiday) | `src/mobility_demand/uncertainty/` | Holiday warning + no-future-leakage tests | `78.51%` in-cal coverage; Dec 25 holiday flagged | `VERIFIED` |
| REQ-17 | Operations | Aggregate operational recommendations without inventing station-level claims | `src/mobility_demand/recommendations/operator_advisor.py` | Unit tests checking scope & peak alignment | Scope disclaimer & peak alignment verified | `VERIFIED` |
| REQ-18 | App | Interactive Streamlit dashboard (Explorer, Model Comparison, Explanation Validation, Methodology) | `app/Home.py`, `app/pages/`, `app/components/` | App integration & `AppTest` (`tests/app/`) | All 4 pages & model switching passed `AppTest` | `VERIFIED` |
| REQ-19 | Docs | Complete README, ~1-page explanation write-up, leakage/methodology/limitations/demo script | `README.md`, `docs/*.md` | Documentation consistency review | All docs match measured outputs; demo video pending user recording | `IMPLEMENTED` |
| REQ-20 | QA & CI | Automated `pytest` + `ruff` checks + GitHub Actions CI + milestone GitHub pushes | `tests/`, `.github/workflows/ci.yml` | CI & local `pytest`/`ruff` runs (`28 passed`) | Local checks verified; remote push blocked on missing repo | `IMPLEMENTED` |
