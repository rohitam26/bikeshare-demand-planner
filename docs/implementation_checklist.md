# 138-Point Master Engineering, Security & Submission Checklist

**Project:** Mobility Demand Modeling System — Bike-Share Demand Planner with Explainable Forecasts  
**Repository:** `https://github.com/rohitam26/mobility-demand-modeling-system` (Private; `origin` configured, push currently blocked by remote `object-format=sha256` vs. local `sha1`)  
**Branches:** `main` (`0258458`), `rap-assignment` (`a0988bc`+)  

Status definitions:
- `VERIFIED`: Implemented and confirmed with direct test/command/file evidence.
- `TESTED`: Relevant test/check executed successfully.
- `IMPLEMENTED`: Implemented cleanly; external verification or integration outstanding.
- `BLOCKED`: Blocked by external configuration/access (`object-format=sha256` remote mismatch).
- `NOT STARTED`: Pending human action (e.g., 3–5 minute video recording).
- `NOT APPLICABLE`: Justified outside scope.

---

## Summary Totals (Reconciles to 138 Items)

| Section | Items | VERIFIED | TESTED | IMPLEMENTED | BLOCKED | NOT STARTED | NOT APPLICABLE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. Workspace and Git setup | 9 | 9 | 0 | 0 | 0 | 0 | 0 |
| 2. GitHub security | 12 | 6 | 0 | 0 | 6 | 0 | 0 |
| 3. ML data and model security | 12 | 12 | 0 | 0 | 0 | 0 | 0 |
| 4. Data validation and forecast integrity | 13 | 13 | 0 | 0 | 0 | 0 | 0 |
| 5. Modeling and experiments | 12 | 12 | 0 | 0 | 0 | 0 | 0 |
| 6. Explainability and uncertainty | 14 | 14 | 0 | 0 | 0 | 0 | 0 |
| 7. Application and operator planning | 15 | 15 | 0 | 0 | 0 | 0 | 0 |
| 8. Engineering quality and CI | 13 | 11 | 0 | 1 | 1 | 0 | 0 |
| 9. Git commits and pushes | 19 | 13 | 0 | 0 | 6 | 0 | 0 |
| 10. Submission and demo | 19 | 13 | 0 | 0 | 1 | 5 | 0 |
| **TOTAL** | **138** | **118** | **0** | **1** | **14** | **5** | **0** |

**Verified Completion:** `118 / 138` (`85.5%`) — Remaining `20` items are `1` IMPLEMENTED (CI local parity / awaiting remote CI trigger), `14` BLOCKED (by GitHub remote `object-format=sha256` vs. local `sha1` mismatch), and `5` NOT STARTED (user demo video recording, link insertion, and optional `.docx` archival).

---

## 1. Workspace and Git Setup (9 Items)

| ID | Item | Status | Evidence File / URL | Command / Test | Actual Result | Commit SHA | Outstanding Action |
|---|---|---|---|---|---|---|---|
| CHK-001 | Confirm active workspace `E:\develop\rap-ml-engineering-assignment` | `VERIFIED` | Workspace root | `Get-Location`, `Test-Path .` | Workspace confirmed | `0258458` | — |
| CHK-002 | Verify Python 3.12 runtime | `VERIFIED` | `.python-version` | `uv python list` | `Python 3.12.16` | `0258458` | — |
| CHK-003 | Configure `uv` dependency management and lockfile | `VERIFIED` | `pyproject.toml`, `uv.lock` | `uv sync --locked --dev` | 65 packages synced | `0258458` | — |
| CHK-004 | Initialize Git repository safely without overwriting work | `VERIFIED` | `.git/` | `git init -b main` | Repo initialized on `main` | `0258458` | — |
| CHK-005 | Preserve clean `main` baseline commit | `VERIFIED` | `main` branch | `git log -1 main` | `0258458` preserved | `0258458` | — |
| CHK-006 | Create and develop on `rap-assignment` branch | `VERIFIED` | `rap-assignment` branch | `git branch -vv` | Active branch `rap-assignment` | `dc6c6d0` | — |
| CHK-007 | Configure `.gitignore` before data/artifact creation | `VERIFIED` | `.gitignore` | `git status --short` | Raw data, `.env`, binaries excluded | `a0988bc` | — |
| CHK-008 | Create `.env.example` with non-sensitive dummy defaults | `VERIFIED` | `.env.example` | `scripts/security_audit.py` | Zero secrets; safe defaults | `0258458` | — |
| CHK-009 | Configure `origin` to new private GitHub repository URL | `VERIFIED` | `.git/config` | `git remote -v` | `https://github.com/rohitam26/mobility-demand-modeling-system.git` | `a0988bc` | — |

## 2. GitHub Security (12 Items)

| ID | Item | Status | Evidence File / URL | Command / Test | Actual Result | Commit SHA | Outstanding Action |
|---|---|---|---|---|---|---|---|
| CHK-010 | Verify private repository accessibility via local credentials | `VERIFIED` | `origin` | `git ls-remote origin` | Reachable (`EXIT:0`, `unborn HEAD`) | — | — |
| CHK-011 | Keep repository visibility private | `VERIFIED` | Prompt / GitHub owner setup | User confirmation | Private repository confirmed | — | — |
| CHK-012 | Never print or store tokens/passwords in files or logs | `VERIFIED` | `scripts/security_audit.py` | `uv run python scripts/security_audit.py` | 0 secrets in 103 files & 15 commits | `a0988bc` | — |
| CHK-013 | Scan full Git commit history for secrets | `VERIFIED` | `scripts/security_audit.py` | `git log --all -p` regex scan | 0 secrets across 15 commits | `a0988bc` | — |
| CHK-014 | Use least-privilege GitHub Actions workflow permissions | `VERIFIED` | `.github/workflows/ci.yml` | File inspection | `permissions: contents: read` | `24787d4` | — |
| CHK-015 | Pin third-party GitHub Actions cleanly (`@v4`) | `VERIFIED` | `.github/workflows/ci.yml` | File inspection | `actions/checkout@v4`, `setup-uv@v4` | `0258458` | — |
| CHK-016 | Verify GitHub Secret Scanning enabled | `BLOCKED` | GitHub Repo Settings | `gh` CLI unavailable & repo unpushed | Cannot read/toggle remote settings | — | Owner verify in GitHub Settings |
| CHK-017 | Verify GitHub Push Protection enabled | `BLOCKED` | GitHub Repo Settings | `gh` CLI unavailable | Cannot read/toggle remote settings | — | Owner verify in GitHub Settings |
| CHK-018 | Verify Dependabot alerts enabled | `BLOCKED` | GitHub Repo Settings | `gh` CLI unavailable | Cannot read/toggle remote settings | — | Owner verify in GitHub Settings |
| CHK-019 | Verify Dependency Graph enabled | `BLOCKED` | GitHub Repo Settings | `gh` CLI unavailable | Cannot read/toggle remote settings | — | Owner verify in GitHub Settings |
| CHK-020 | Configure branch protection / ruleset on `main` | `BLOCKED` | GitHub Repo Settings | Push blocked by `sha256` mismatch | Branch not yet on remote | — | Owner enable after push |
| CHK-021 | Require CI status check before merging `rap-assignment` | `BLOCKED` | GitHub Repo Settings | Push blocked by `sha256` mismatch | Branch not yet on remote | — | Owner enable after push |

## 3. ML Data and Model Security (12 Items)

| ID | Item | Status | Evidence File / URL | Command / Test | Actual Result | Commit SHA | Outstanding Action |
|---|---|---|---|---|---|---|---|
| CHK-022 | Exclude raw UCI dataset (`data/raw/*`) from Git | `VERIFIED` | `.gitignore` | `git ls-files data/raw` | Only `.gitkeep` tracked | `0258458` | — |
| CHK-023 | Exclude processed parquet datasets (`data/processed/*`) | `VERIFIED` | `.gitignore` | `git ls-files data/processed` | Only `.gitkeep` tracked | `0258458` | — |
| CHK-024 | Exclude binary `.joblib`/`.pkl` artifacts from Git | `VERIFIED` | `.gitignore` | `scripts/security_audit.py` | 0 binary checkpoints tracked | `a0988bc` | — |
| CHK-025 | Keep raw data immutable (never overwrite `hour.csv`) | `VERIFIED` | `src/mobility_demand/data/loader.py` | `scripts/download_data.py` | SHA-256 `e03de4ee...` preserved | `dc6c6d0` | — |
| CHK-026 | Exclude `casual` & `registered` from prediction features | `VERIFIED` | `src/mobility_demand/features/contract.py` | `tests/leakage/test_leakage_prevention.py` | Forbidden columns rejected | `786dcca` | — |
| CHK-027 | Exclude target-day observed weather from operational features | `VERIFIED` | `src/mobility_demand/features/contract.py` | `test_same_day_weather_mutation_and_single_origin_invariance` | Forecast invariant to weather edits | `786dcca` | — |
| CHK-028 | Enforce `LeakageError` on history rows past `forecast_origin` | `VERIFIED` | `src/mobility_demand/features/contract.py` | `test_rejects_history_containing_target_day_rows` | `LeakageError` raised | `786dcca` | — |
| CHK-029 | Enforce `LeakageError` on lags `< 24h` | `VERIFIED` | `src/mobility_demand/features/builder.py` | `test_rejects_lags_shorter_than_24_hours` | `LeakageError` raised | `786dcca` | — |
| CHK-030 | Prevent unsafe arbitrary pickle loading from untrusted inputs | `VERIFIED` | `app/components/state.py` | Code audit | Only local pipeline-generated calibrator loaded | `2fa103b` | — |
| CHK-031 | Prohibit logging raw secrets or private user paths | `VERIFIED` | `scripts/security_audit.py` | Regex scan across `src/`, `app/`, `scripts/` | 0 raw local paths or tokens | `a0988bc` | — |
| CHK-032 | Validate all dependency compatibility (`uv pip check`) | `VERIFIED` | `pyproject.toml`, `uv.lock` | `uv pip check` | 65 packages compatible | `0258458` | — |
| CHK-033 | Avoid hardcoded absolute machine paths in runtime code | `VERIFIED` | `src/mobility_demand/config.py` | `scripts/security_audit.py` | Relative paths from `Path(__file__)` | `0258458` | — |

## 4. Data Validation and Forecast Integrity (13 Items)

| ID | Item | Status | Evidence File / URL | Command / Test | Actual Result | Commit SHA | Outstanding Action |
|---|---|---|---|---|---|---|---|
| CHK-034 | Acquire official UCI Bike Sharing dataset | `VERIFIED` | `scripts/download_data.py` | `uv run python scripts/download_data.py` | `17,379` rows downloaded | `dc6c6d0` | — |
| CHK-035 | Record dataset source URL and citation | `VERIFIED` | `README.md`, `docs/DATA_DICTIONARY.md` | File inspection | UCI #275 & Fanaee-T cited | `dc6c6d0` | — |
| CHK-036 | Validate schema, types, nulls, and category ranges | `VERIFIED` | `src/mobility_demand/data/validation.py` | `scripts/validate_data.py` | `reports/data_validation.json` passed | `dc6c6d0` | — |
| CHK-037 | Parse `dteday` + `hr` into chronological `timestamp` | `VERIFIED` | `src/mobility_demand/data/loader.py` | `test_load_hourly_data_parses_timestamp_and_errors_on_missing_file` | Strictly monotonic timestamps | `dc6c6d0` | — |
| CHK-038 | Detect duplicate rows and duplicate timestamps | `VERIFIED` | `src/mobility_demand/data/validation.py` | `test_validate_detects_missing_timestamps_and_duplicates` | `0` duplicates in UCI; test catches dups | `dc6c6d0` | — |
| CHK-039 | Detect missing hourly timestamps (`165` gaps) without inventing counts | `VERIFIED` | `reports/data_validation.json` | `scripts/validate_data.py` | `165` missing slots logged; `0` fabricated | `dc6c6d0` | — |
| CHK-040 | Dynamically establish final 28-day holdout (`2012-12-04..2012-12-31`) | `VERIFIED` | `src/mobility_demand/forecasting/splits.py` | `test_split_final_28_days_chronological` | `670` observed rows across 28 days | `786dcca` | — |
| CHK-041 | Enforce single daily origin `(D-1) 23:00` for all 24 hours | `VERIFIED` | `src/mobility_demand/features/contract.py` | `test_same_day_weather_mutation_and_single_origin_invariance` | Identical origin stats across 24h | `786dcca` | — |
| CHK-042 | Verify target-day `cnt` mutation leaves forecasts unchanged | `VERIFIED` | `tests/leakage/test_leakage_prevention.py` | `test_target_day_demand_mutation_does_not_alter_any_model_forecast` | Exact match across all 3 models | `90e21ca` | — |
| CHK-043 | Verify lag alignment across missing historical hours | `VERIFIED` | `tests/unit/test_features.py` | `test_lag_lookup_respects_timestamps_across_missing_hours` | Timestamp lookup exact across gaps | `786dcca` | — |
| CHK-044 | Verify year-boundary rollover (`2012-12-31` -> `2013-01-01`) | `VERIFIED` | `tests/leakage/test_leakage_prevention.py` | `test_target_day_demand_mutation_does_not_alter_any_model_forecast` | 24 finite predictions generated | `90e21ca` | — |
| CHK-045 | Verify `build_training_dataset` equivalence to single-origin `build_features` | `VERIFIED` | `tests/unit/test_features.py` | `test_build_training_dataset_matches_single_origin_builder` | Bit-for-bit frame equality | `a3e56c4` | — |
| CHK-046 | Document forecast-time availability of every feature | `VERIFIED` | `docs/leakage_prevention.md`, `contract.py` | File & UI inspection | Complete catalog published | `786dcca` | — |

## 5. Modeling and Experiments (12 Items)

| ID | Item | Status | Evidence File / URL | Command / Test | Actual Result | Commit SHA | Outstanding Action |
|---|---|---|---|---|---|---|---|
| CHK-047 | Implement shared `BaseForecaster` interface | `VERIFIED` | `src/mobility_demand/models/base.py` | `tests/unit/test_models.py` | Consistent `fit`/`predict_day`/`get_config` | `f38ba66` | — |
| CHK-048 | Implement Model A: `SeasonalNaiveBaseline` (`t - 168h`) | `VERIFIED` | `src/mobility_demand/models/baseline.py` | `test_seasonal_naive_exact_lag_168_and_fallback` | MAE `62.88`, RMSE `110.18` | `f38ba66` | — |
| CHK-049 | Implement Model B: `HistGBRForecaster` | `VERIFIED` | `src/mobility_demand/models/gradient_boosting.py` | `test_histgbr_fit_predict_and_reproducibility` | MAE `41.11`, RMSE `68.28` | `f38ba66` | — |
| CHK-050 | Implement Model C: `ClassicalMSTLArimaForecaster` | `VERIFIED` | `src/mobility_demand/models/classical_forecaster.py` | `test_classical_mstl_arima_fit_predict_and_origin_guard` | MAE `67.39`, RMSE `101.36` | `f38ba66` | — |
| CHK-051 | Screen SARIMA vs. Harmonic ARIMAX vs. MSTL+ARIMA pre-test | `VERIFIED` | `docs/TECHNICAL_DECISIONS.md` (`TD-04`) | 7-day pre-test benchmark | `MSTL+ARIMA` fastest & lowest MAE | `f38ba66` | — |
| CHK-052 | Tune >=3 hyperparameter dimensions strictly pre-test | `VERIFIED` | `scripts/run_tuning.py`, `experiments/results/` | `uv run python scripts/run_tuning.py` | 14 runs (`TUNE-C4` val MAE `56.14`) | `5bd5eb0` | — |
| CHK-053 | Log tuning hypotheses, params, metrics, and runtime | `VERIFIED` | `experiments/results/tuning_experiments.csv`, `EXPERIMENT_LOG.md` | File inspection | All 14 runs logged | `5bd5eb0` | — |
| CHK-054 | Execute rolling 24h evaluation across all 28 test days | `VERIFIED` | `scripts/run_evaluation.py`, `rolling_origin.py` | `uv run python scripts/run_evaluation.py` | `672` predicted / `670` observed | `5bd5eb0` | — |
| CHK-055 | Independently verify MAE and RMSE from saved predictions | `VERIFIED` | `artifacts/evaluation/test_predictions_28d.parquet` | Python recalculation | Exact match (`41.11`/`62.88`/`67.39`) | `6d33360` | — |
| CHK-056 | Verify complete 28-day CPU runtime < 600s | `VERIFIED` | `reports/evaluation_summary.json` | Fresh `run_evaluation.py` benchmark | **`199.46s`** (`3.32 min < 600s`) | `6d33360` | — |
| CHK-057 | Analyze segmented performance (working/weekend/peak/holiday) | `VERIFIED` | `reports/evaluation_summary.json`, `docs/EVALUATION.md` | `compute_segmented_evaluation` | Holiday MAE cut `82.1%` (`35.34` vs `197.35`) | `5bd5eb0` | — |
| CHK-058 | Justify final model selection (`HistGBR`) on accuracy, speed, explainability | `VERIFIED` | `docs/model_selection.md` | File inspection | Multi-criteria justification documented | `f79f10c` | — |

## 6. Explainability and Uncertainty (14 Items)

| ID | Item | Status | Evidence File / URL | Command / Test | Actual Result | Commit SHA | Outstanding Action |
|---|---|---|---|---|---|---|---|
| CHK-059 | Define comparable-day reference strictly from pre-origin data | `VERIFIED` | `explainability/feature_attribution.py` | `compute_comparable_day_reference` | 56-day working/non-working profile | `505431d` | — |
| CHK-060 | Implement day-level explanation vs. comparable reference | `VERIFIED` | `explainability/natural_language.py` | `test_explanations_switch_with_model_and_reconcile` | Daily delta & drivers rendered | `505431d` | — |
| CHK-061 | Implement top-3 predicted peak-hour explanations | `VERIFIED` | `explainability/feature_attribution.py` | `test_explanations_switch_with_model_and_reconcile` | Exact 3 peak explanations | `505431d` | — |
| CHK-062 | Verify TreeSHAP additive reconciliation (`< 1e-2`) | `VERIFIED` | `explainability/feature_attribution.py` | `test_explanations_switch_with_model_and_reconcile` | `reconciliation_abs_error < 1e-2` | `505431d` | — |
| CHK-063 | Implement rule-faithful Baseline explanation (no fake SHAP) | `VERIFIED` | `explainability/baseline_explanation.py` | `test_explanations_switch_with_model_and_reconcile` | Cites exact `t - 168h` timestamp | `505431d` | — |
| CHK-064 | Implement component-faithful Classical explanation | `VERIFIED` | `explainability/baseline_explanation.py` | `test_explanations_switch_with_model_and_reconcile` | Uses MSTL daily/weekly/trend | `505431d` | — |
| CHK-065 | Verify explanations update dynamically when model switches | `VERIFIED` | `tests/app/test_app_integration.py` | `test_prediction_service_switches_all_three_models` | Distinct prose & evidence per model | `505431d` | — |
| CHK-066 | Enforce plain-language text free of raw variable names | `VERIFIED` | `explainability/natural_language.py` | `test_jargon_guard_catches_raw_variables` | `assert_no_technical_jargon` passed | `505431d` | — |
| CHK-067 | Store structured `ExplanationEvidence` with non-causal disclaimer | `VERIFIED` | `explainability/schema.py` | Schema & UI inspection | All required fields populated | `505431d` | — |
| CHK-068 | Implement history-consistent perturbation validation (`build_features`) | `VERIFIED` | `explainability/validation.py` | `scripts/run_explanation_validation.py` | `14 PASS, 8 FAIL, 1 INC, 4 INVALID` | `6d33360` | — |
| CHK-069 | Preserve initial `13/27` perturbation results for comparison | `VERIFIED` | `docs/EXPLANATION_VALIDATION.md` | File inspection | Before/after table documented | `6d33360` | — |
| CHK-070 | Calibrate 80% prediction intervals strictly on pre-test residuals | `VERIFIED` | `uncertainty/calibrator.py` | `scripts/run_evaluation.py` | Pre-test `78.51%` calibration cov | `505431d` | — |
| CHK-071 | Evaluate out-of-sample 80% empirical coverage & interval width | `VERIFIED` | `uncertainty/calibrator.py` | Independent recalculation | **`86.42%`** cov, `159.36` width | `90e21ca` | — |
| CHK-072 | Flag unusual/holiday days using forecast-time signals only | `VERIFIED` | `uncertainty/calibrator.py` | `test_holiday_uncertainty_flag_and_recommendation_scope` | `2012-12-25` flagged `High Uncertainty` | `505431d` | — |

## 7. Application and Operator Planning (15 Items)

| ID | Item | Status | Evidence File / URL | Command / Test | Actual Result | Commit SHA | Outstanding Action |
|---|---|---|---|---|---|---|---|
| CHK-073 | Decouple forecasting/explanation logic from UI via `prediction_service` | `VERIFIED` | `forecasting/prediction_service.py` | Code & import inspection | Zero duplicated logic in `app/` | `505431d` | — |
| CHK-074 | Build Forecast Explorer page (`app/Home.py`) | `VERIFIED` | `app/Home.py` | `AppTest` + live screenshot | `01_forecast_explorer.png` verified | `e0f5710` | — |
| CHK-075 | Include interactive Date Picker (28 test days + future `2013-01-01`) | `VERIFIED` | `app/Home.py` | `test_home_forecast_explorer_renders_and_switches_model` | Date switching passes | `e0f5710` | — |
| CHK-076 | Include Model Selector updating forecasts, metrics, and explanations | `VERIFIED` | `app/Home.py` | `test_home_forecast_explorer_renders_and_switches_model` | Model switching passes | `e0f5710` | — |
| CHK-077 | Display Expected Peak Hour & Predicted Daily Rentals KPIs | `VERIFIED` | `app/Home.py` | `01_forecast_explorer.png` | Both KPI cards rendered | `e0f5710` | — |
| CHK-078 | Render 24-hour Plotly predicted vs. actual chart with 80% band | `VERIFIED` | `app/components/charts.py` | `01_forecast_explorer.png` | Chart & peak annotations clear | `2fa103b` | — |
| CHK-079 | Show future date (`2013-01-01`) without fabricated actuals | `VERIFIED` | `app/Home.py` | `test_future_date_returns_predictions_without_fabricated_actuals` | Displays `Future / Unavailable` | `e0f5710` | — |
| CHK-080 | Display Top-3 Peak Hours table & explanations | `VERIFIED` | `app/Home.py` | `01_forecast_explorer.png` | Rank, Window, Predicted, Ref rendered | `2fa103b` | — |
| CHK-081 | Display reliability warning banner on unusual/holiday days | `VERIFIED` | `app/Home.py` | `test_home_forecast_explorer_renders_and_switches_model` | `st.warning` triggered on Dec 25 | `2fa103b` | — |
| CHK-082 | Generate aggregate operator recommendations (no station claims) | `VERIFIED` | `recommendations/operator_advisor.py` | `test_holiday_uncertainty_flag_and_recommendation_scope` | Scope disclaimer enforced | `505431d` | — |
| CHK-083 | Build Model Laboratory page (`01_Model_Laboratory.py`) | `VERIFIED` | `app/pages/01_Model_Laboratory.py` | `test_model_laboratory_and_trust_pages_render_without_error` | `02_model_laboratory.png` verified | `6d33360` | — |
| CHK-084 | Display Runtime vs. Accuracy scatter & tuning tables | `VERIFIED` | `app/pages/01_Model_Laboratory.py` | `02_model_laboratory.png` | Unclipped labels & 600s budget line | `6d33360` | — |
| CHK-085 | Build Explanation & Trust Center page (`02_Explanation_and_Trust.py`) | `VERIFIED` | `app/pages/02_Explanation_and_Trust.py` | `test_model_laboratory_and_trust_pages_render_without_error` | `03_explanation_and_trust.png` verified | `6d33360` | — |
| CHK-086 | Distinguish attribution, history comparison, and 4-way validation in UI | `VERIFIED` | `app/pages/02_Explanation_and_Trust.py` | `03_explanation_and_trust.png` | Cards & 4-status counters rendered | `6d33360` | — |
| CHK-087 | Handle missing artifacts/data gracefully in UI (`st.error`/`st.stop`) | `VERIFIED` | `app/Home.py`, `tests/app/test_streamlit_pages.py` | Code inspection & CI fallback branch | No uncaught exceptions | `2fa103b` | — |

## 8. Engineering Quality and CI (13 Items)

| ID | Item | Status | Evidence File / URL | Command / Test | Actual Result | Commit SHA | Outstanding Action |
|---|---|---|---|---|---|---|---|
| CHK-088 | Modular package structure under `src/mobility_demand/` | `VERIFIED` | `src/mobility_demand/` | Directory & import audit | 8 cohesive domain subpackages | `505431d` | — |
| CHK-089 | Type annotations and docstrings across public modules | `VERIFIED` | `src/mobility_demand/**/*.py` | Static review + Ruff | Consistent `from __future__ import annotations` | `505431d` | — |
| CHK-090 | Centralized configuration (`ProjectConfig`) & deterministic seed | `VERIFIED` | `src/mobility_demand/config.py` | `tests/unit/test_config.py` | `random_seed=42`, `test_days=28` | `0258458` | — |
| CHK-091 | Pass Ruff lint checks (`ruff check .`) | `VERIFIED` | `pyproject.toml` | `uv run ruff check .` | `All checks passed!` | `a0988bc` | — |
| CHK-092 | Pass Ruff format checks (`ruff format --check .`) | `VERIFIED` | `pyproject.toml` | `uv run ruff format --check .` | `78 files already formatted` | `a0988bc` | — |
| CHK-093 | Pass full `pytest` suite (`0` skipped) | `VERIFIED` | `tests/` | `uv run pytest` | `30 passed in 44.57s` | `a0988bc` | — |
| CHK-094 | Include unit, leakage, explainability, and app tests | `VERIFIED` | `tests/{unit,leakage,explainability,app}/` | `uv run pytest` | All 4 suites pass | `90e21ca` | — |
| CHK-095 | Eliminate circular imports across package layers | `VERIFIED` | `features/contract.py`, `models/*.py` | `uv run pytest` | Acyclic import graph | `a3e56c4` | — |
| CHK-096 | Add MIT `LICENSE` file | `VERIFIED` | `LICENSE` | File inspection | MIT License present | `24787d4` | — |
| CHK-097 | Configure GitHub Actions CI (`ci.yml`) for Python 3.12 + uv | `VERIFIED` | `.github/workflows/ci.yml` | YAML inspection | Runs `uv sync`, Ruff, import, Pytest | `24787d4` | — |
| CHK-098 | Verify clean-clone reproducibility (`uv sync`, download, validate, pytest) | `VERIFIED` | Local clean clone in `%TEMP%` | Clean-clone test script | Sync, download, validate, 30 tests passed | `a0988bc` | — |
| CHK-099 | Verify CI workflow parity locally | `IMPLEMENTED` | `.github/workflows/ci.yml` | All CI steps verified locally | Local parity passed; remote run pending push | `24787d4` | Verify on GitHub Actions after push |
| CHK-100 | Observe passing GitHub Actions CI run on GitHub | `BLOCKED` | GitHub Actions | Push blocked by `sha256` remote mismatch | Cannot trigger remote CI yet | — | Re-check after repo hash fix & push |

## 9. Git Commits and Pushes (19 Items)

| ID | Item | Status | Evidence File / URL | Command / Test | Actual Result | Commit SHA | Outstanding Action |
|---|---|---|---|---|---|---|---|
| CHK-101 | Commit 01: Initialize project configuration & audit | `VERIFIED` | `main` | `git log --oneline` | `0258458` committed | `0258458` | — |
| CHK-102 | Commit 02: Data ingestion, validation & EDA | `VERIFIED` | `rap-assignment` | `git log --oneline` | `dc6c6d0` committed | `dc6c6d0` | — |
| CHK-103 | Commit 03: Forecast-origin-aware feature pipeline | `VERIFIED` | `rap-assignment` | `git log --oneline` | `786dcca` committed | `786dcca` | — |
| CHK-104 | Commit 04: Baseline, HistGBR, and MSTL+ARIMA models | `VERIFIED` | `rap-assignment` | `git log --oneline` | `f38ba66` committed | `f38ba66` | — |
| CHK-105 | Commit 05: O(N) training matrix optimization & import cleanup | `VERIFIED` | `rap-assignment` | `git log --oneline` | `a3e56c4` committed | `a3e56c4` | — |
| CHK-106 | Commit 06: Chronological tuning & 28-day rolling evaluation | `VERIFIED` | `rap-assignment` | `git log --oneline` | `5bd5eb0` committed | `5bd5eb0` | — |
| CHK-107 | Commit 07: Explainability, perturbation validation & uncertainty | `VERIFIED` | `rap-assignment` | `git log --oneline` | `505431d` committed | `505431d` | — |
| CHK-108 | Commit 08: Interactive Streamlit dashboard & AppTest | `VERIFIED` | `rap-assignment` | `git log --oneline` | `2fa103b` committed | `2fa103b` | — |
| CHK-109 | Commit 09: Engineering docs, write-up, and README | `VERIFIED` | `rap-assignment` | `git log --oneline` | `7797493` committed | `7797493` | — |
| CHK-110 | Commit 10: Out-of-sample coverage & adversarial mutation tests | `VERIFIED` | `rap-assignment` | `git log --oneline` | `90e21ca` committed | `90e21ca` | — |
| CHK-111 | Commit 11: Model Laboratory & Explanation/Trust UI upgrade | `VERIFIED` | `rap-assignment` | `git log --oneline` | `e0f5710` committed | `e0f5710` | — |
| CHK-112 | Commit 12–15: Security, perturbation remediation, screenshots & hygiene | `VERIFIED` | `rap-assignment` | `git log --oneline` | `24787d4`, `6d33360`, `f79f10c`, `a0988bc` | `a0988bc` | — |
| CHK-113 | Verify clean working tree with zero untracked junk | `VERIFIED` | Workspace | `git status --short` | Clean before final doc commit | `a0988bc` | — |
| CHK-114 | Push `main` branch to `origin` | `BLOCKED` | `https://github.com/rohitam26/mobility-demand-modeling-system.git` | `git push -u origin main` | `remote does not support hash algorithm` (`sha256` vs `sha1`) | — | Recreate repo as SHA-1 or convert local to SHA-256 |
| CHK-115 | Push `rap-assignment` branch to `origin` | `BLOCKED` | `https://github.com/rohitam26/mobility-demand-modeling-system.git` | `git push -u origin rap-assignment` | `remote does not support hash algorithm` (`sha256` vs `sha1`) | — | Push after resolving repo hash mismatch |
| CHK-116 | Verify remote branch heads (`git ls-remote --heads origin`) | `BLOCKED` | Remote refs | `git ls-remote --heads origin` | Empty (push blocked) | — | Verify after push |
| CHK-117 | Verify remote commit SHAs match local `main` & `rap-assignment` | `BLOCKED` | Remote refs | `git branch -vv` | No upstream tracking yet | — | Verify after push |
| CHK-118 | Open Pull Request `rap-assignment` -> `main` on GitHub | `BLOCKED` | GitHub PR | Push blocked | Branches not yet published | — | Open PR after push |
| CHK-119 | Preserve history without force-push or fabricated timestamps | `BLOCKED` | Remote policy | `git push` policy | Local history preserved intact; remote awaiting compatible repo | — | Push cleanly without `--force` |

## 10. Submission and Demo (19 Items)

| ID | Item | Status | Evidence File / URL | Command / Test | Actual Result | Commit SHA | Outstanding Action |
|---|---|---|---|---|---|---|---|
| CHK-120 | Complete `README.md` with install, run, metrics, policy & limitations | `VERIFIED` | `README.md` | File & command audit | All commands & metrics verified | `f79f10c` | — |
| CHK-121 | Verify README uses relative paths (no `file:///` links) | `VERIFIED` | `README.md`, `docs/*.md` | Regex scan | 0 `file:///` references | `f79f10c` | — |
| CHK-122 | Complete ~1-page explanation methodology write-up | `VERIFIED` | `docs/explanation_method_writeup.md` | File inspection | Covers SHAP, baseline, validation, limits | `7797493` | — |
| CHK-123 | Document evaluation & error analysis (`EVALUATION.md`) | `VERIFIED` | `docs/EVALUATION.md` | File inspection | Matches `evaluation_summary.json` | `f79f10c` | — |
| CHK-124 | Document testing evidence (`TESTING.md`) | `VERIFIED` | `docs/TESTING.md` | File inspection | 30 passing tests documented | `24787d4` | — |
| CHK-125 | Document data & leakage policy (`data_and_leakage.md`, `leakage_prevention.md`) | `VERIFIED` | `docs/data_and_leakage.md` | File inspection | Origin & weather rules explicit | `24787d4` | — |
| CHK-126 | Document model selection & tuning (`model_selection.md`, `EXPERIMENT_LOG.md`) | `VERIFIED` | `docs/model_selection.md`, `experiments/EXPERIMENT_LOG.md` | File inspection | All 14 runs + screening documented | `f79f10c` | — |
| CHK-127 | Document system limitations (`docs/limitations.md`) | `VERIFIED` | `docs/limitations.md` | File inspection | Weather, station scope, holidays covered | `7797493` | — |
| CHK-128 | Document security checklist (`docs/security_checklist.md`) | `VERIFIED` | `docs/security_checklist.md` | File inspection | Hygiene & scan verified | `24787d4` | — |
| CHK-129 | Capture genuine screenshot of Forecast Explorer (`01_forecast_explorer.png`) | `VERIFIED` | `reports/screenshots/01_forecast_explorer.png` | Chrome CDP + visual check | `273,447` bytes; chart & KPIs verified | `f79f10c` | — |
| CHK-130 | Capture genuine screenshot of Model Laboratory (`02_model_laboratory.png`) | `VERIFIED` | `reports/screenshots/02_model_laboratory.png` | Chrome CDP + visual check | `212,563` bytes; scatter unclipped | `f79f10c` | — |
| CHK-131 | Capture genuine screenshot of Explanation & Trust (`03_explanation_and_trust.png`) | `VERIFIED` | `reports/screenshots/03_explanation_and_trust.png` | Chrome CDP + visual check | `235,113` bytes; 4-way counts verified | `f79f10c` | — |
| CHK-132 | Prepare complete 3–5 min demo script (`docs/demo_script.md`) | `VERIFIED` | `docs/demo_script.md` | File inspection | 7 segments + verbatim leakage statement | `24787d4` | — |
| CHK-133 | Record 3–5 minute live app demo video (normal day, model switch, holiday) | `NOT STARTED` | `docs/demo_script.md` | Manual screen recording | Pending user recording | — | Record actual Streamlit walkthrough |
| CHK-134 | Record Model Comparison & Perturbation Validation segments in demo | `NOT STARTED` | `docs/demo_script.md` | Manual screen recording | Pending user recording | — | Record pages 2 & 3 live |
| CHK-135 | Record ~30s verbatim leakage statement in demo video | `NOT STARTED` | `docs/demo_script.md` | Manual voice-over | Pending user recording | — | Read statement in `demo_script.md` |
| CHK-136 | Insert verified demo video URL into `README.md` | `NOT STARTED` | `README.md` | Manual update | Placeholder present; no fake link | — | Add URL once video uploaded |
| CHK-137 | Archive original `Bike Share Demand Planner.docx` in `docs/assignment/` | `NOT STARTED` | `docs/assignment/README.md` | File check | `.docx` not present locally | — | User copy DOCX if desired |
| CHK-138 | Final GitHub submission verification (repo URL, PR, CI green, video link) | `BLOCKED` | `https://github.com/rohitam26/mobility-demand-modeling-system` | Remote push + CI + demo | Blocked on SHA-1/SHA-256 repo push + demo video | — | Resolve repo hash, push, & add video |
