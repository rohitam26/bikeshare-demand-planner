# Mobility Demand Modeling System

**Explainable 24-Hour-Ahead Bike-Share Demand Forecasting & Operational Planning**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Package Manager uv](https://img.shields.io/badge/uv-locked-5A45FF)
![License MIT](https://img.shields.io/badge/License-MIT-green)

A reproducible, leakage-free bike-share demand forecasting and operations decision-support system built on the [UCI Bike Sharing hourly dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) (`17,379` rows, 2011–2012). Every evening at `23:00:00`, the system issues joint 24-hour predictions for the next day (`00:00`–`23:00`), model-faithful explanations, calibrated uncertainty intervals, and fleet-staging guidance through an interactive Streamlit dashboard.

### Headline Verified Results (Untouched 28-Day Holdout: `2012-12-04` to `2012-12-31`)
- **Selected Production Model (`hist_gradient_boosting`, `TUNE-C4`):** **`41.1099` MAE** / **`68.2840` RMSE** (`34.6%` lower MAE than Seasonal Naive `62.8776`, `39.0%` lower than Classical `MSTL+ARIMA` `67.3867`).
- **Public Holiday Accuracy (`2012-12-25`):** **`35.34` MAE**, an **82.1%** reduction vs. Seasonal Naive (`197.35` MAE).
- **Uncertainty Calibration:** **`86.42%`** out-of-sample 80% empirical prediction interval coverage (`mean width = 159.36` rentals/hr).
- **End-to-End CPU Runtime:** **`199.46s` (`3.32 min`)** for full 28-day rolling-origin evaluation across all three model families (`30 passed` automated tests, `0` secrets).

---

## Table of Contents

- [Project Overview and Problem Statement](#project-overview-and-problem-statement)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Forecasting Workflow](#forecasting-workflow)
- [Model Evaluation and Selection Flow](#model-evaluation-and-selection-flow)
- [Model Comparison Results](#model-comparison-results)
- [Advanced Pre-Test Experiments](#advanced-pre-test-experiments)
- [Explainability and Uncertainty Methodology](#explainability-and-uncertainty-methodology)
- [Dashboard Screenshots](#dashboard-screenshots)
- [Installation and Execution](#installation-and-execution)
- [Data Download and Validation](#data-download-and-validation)
- [Data Leakage Prevention](#data-leakage-prevention)
- [Testing and Security](#testing-and-security)
- [Repository Structure](#repository-structure)
- [Reproducibility](#reproducibility)
- [Limitations and Future Improvements](#limitations-and-future-improvements)
- [Demo Video](#demo-video)
- [License and Contribution](#license-and-contribution)

---

## Project Overview and Problem Statement

Bike-share operations coordinators must allocate fleet readiness and morning/evening redistribution shifts before midnight for the next operating day (`08:00` morning rush and `17:00–18:00` evening commute). Standard time-series benchmarks either fail sharply on public holidays or rely on target-day weather observations that are unavailable when evening schedules are set.

This system solves the problem with three strict engineering guarantees:
1. **Strict Origin Isolation:** All 24 hourly predictions for day $D$ depend solely on calendar metadata known in advance and historical observations at or before $t_0(D) = (D - 1)\ 23{:}00{:}00$.
2. **Model-Faithful Explainability:** Explanations track the active model selector directly—grouped `TreeSHAP` for `HistGBRForecaster`, exact `t - 168h` lookup provenance for `SeasonalNaiveBaseline`, and additive seasonal/trend/ARIMA decomposition for `ClassicalMSTLArimaForecaster`.
3. **Pre-Test Calibrated Risk Awareness:** Empirical 80% prediction intervals and forecast-time unusual-day advisories (`Normal`, `Elevated Uncertainty`, `High Uncertainty`) expose expected variance without fabricating future weather or missing data points.

---

## Key Features

- **Three Distinct Forecasting Families:** Feature-based `HistGBRForecaster` (`HistGradientBoostingRegressor`), deterministic `SeasonalNaiveBaseline` (`t - 168h`), and classical `ClassicalMSTLArimaForecaster` (`MSTL(24, 168) + ARIMA(2, 0, 1)`).
- **Zero Target-Day Weather Leakage:** `FORBIDDEN_TARGET_OBSERVED_COLUMNS` (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`, `casual`, `registered`, `cnt`) are structurally excluded on target day $D$.
- **Gap-Safe Feature Construction:** Preserves all `165` historical missing timestamps in the raw UCI dataset without synthetic target imputation; lag features resolve via deterministic pre-origin fallbacks.
- **Perturbation Explanation Validator:** Rebuilds dependent lags and rolling statistics via `build_features` to verify history-consistent counterfactual behavior (`3/3` holiday checks passed).
- **3-Page Streamlit Operations Dashboard:** Interactive Forecast Explorer, Model Laboratory, and Explanation & Trust Center powered by a unified [`prediction_service.py`](src/mobility_demand/forecasting/prediction_service.py).

---

## System Architecture

```mermaid
flowchart LR
    Raw["UCI Dataset<br/>data/raw/hour.csv"] --> Val["Data Loader & Validator<br/>data/loader.py & validation.py"]
    Val --> Splits["Chronological Splits<br/>forecasting/splits.py"]
    Splits --> Contract["Origin Contract t0 = (D-1) 23:00<br/>features/contract.py"]
    Contract --> Feat["Gap-Safe Feature Builder<br/>features/builder.py"]
    Feat --> Models["Forecasting Models<br/>SeasonalNaive | HistGBR | MSTL+ARIMA"]
    Models --> Eval["Rolling 24h Evaluator<br/>forecasting/rolling_origin.py"]
    Models --> Svc["Unified Forecast Service<br/>forecasting/prediction_service.py"]
    Splits --> Cal["Pre-Test Residual Calibrator<br/>uncertainty/calibrator.py"]
    Svc --> Exp["Model-Faithful Explainer<br/>explainability/"]
    Exp --> Pert["Perturbation Validator<br/>explainability/validation.py"]
    Svc --> Adv["Operator Advisor<br/>recommendations/operator_advisor.py"]
    Cal --> Svc
    Eval --> UI["Streamlit Dashboard<br/>app/Home.py & app/pages/"]
    Svc --> UI
    Pert --> UI
```

Detailed module boundaries are documented in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Forecasting Workflow

```mermaid
sequenceDiagram
    participant UI as Streamlit UI / CLI Script
    participant Svc as prediction_service
    participant Split as splits & contract
    participant Model as Selected Forecaster
    participant Exp as explainability
    participant Cal as ResidualCalibrator
    participant Adv as operator_advisor

    UI->>Svc: create_forecast_package_for_day(df, target_date, model)
    Svc->>Split: get_forecast_origin(target_date) -> (D-1) 23:00:00
    Svc->>Svc: slice history where timestamp <= forecast_origin
    Svc->>Model: fit(history, forecast_origin)
    Svc->>Model: predict_day(history, target_date, forecast_origin)
    Model-->>Svc: ForecastOutput (24 hourly predictions)
    Svc->>Exp: generate_model_explanation(model, forecast, history, target_date)
    Exp-->>Svc: DailyForecastExplanation (SHAP / Lookup / Decomposition)
    Svc->>Cal: assess_target_day(forecast, history, target_date)
    Cal-->>Svc: DayReliabilityAssessment (80% intervals + alerts)
    Svc->>Adv: generate_operational_recommendations(forecast, reliability)
    Adv-->>Svc: OperationalRecommendation (peak windows + staffing plan)
    Svc-->>UI: DayForecastPackage
```

---

## Model Evaluation and Selection Flow

```mermaid
flowchart TD
    Data["Validated UCI Hourly Data (17,379 rows)"] --> HoldoutSplit["Holdout Split: Pre-Test (<= 2012-12-03) vs Untouched 28d Test"]
    HoldoutSplit --> Tuning["Chronological Pre-Test Tuning (14 runs on 2012-11-06..2012-12-03)"]
    Tuning --> BaseCand["Selected Benchmark: HistGBR (TUNE-C4, 365d window)"]
    HoldoutSplit --> Diagnostics["Phase 3 Diagnostics (Adversarial Validation & Residual Audit)"]
    Diagnostics --> AdvExp["Pre-Test Ablations (Fold 1 & Fold 2: Features, Ridge, Peak Loss, Blends)"]
    AdvExp --> Keep["Retain HistGBR (TUNE-C4) Based on Pre-Test Cost-Benefit & RMSE"]
    BaseCand --> Keep
    Keep --> FinalEval["Untouched 28-Day Daily-Refit Backtest (2012-12-04..2012-12-31)"]
    FinalEval --> Coverage["Out-of-Sample 80% Interval Coverage (86.42%)"]
    FinalEval --> Counterfactual["Perturbation Explanation Validation (27 checks)"]
```

---

## Model Comparison Results

Untouched 28-day daily-refit holdout (`2012-12-04` to `2012-12-31`, `670` observed ground-truth hours across `672` hourly slots; source: [`reports/model_comparison.csv`](reports/model_comparison.csv) & [`reports/evaluation_summary.json`](reports/evaluation_summary.json)):

| Model | Family | Overall MAE | Overall RMSE | Bias (`pred - actual`) | Holiday MAE (`2012-12-25`) | Wall Runtime (s) | Selected |
|---|---|---:|---:|---:|---:|---:|:---:|
| **`hist_gradient_boosting`** (`TUNE-C4`) | Feature-Based ML | **41.1099** | **68.2840** | **+10.79** | **35.34** | 94.81 | **Yes** |
| `seasonal_naive_weekly` (`t - 168h`) | Seasonal Baseline | 62.8776 | 110.1835 | +35.46 | 197.35 | 2.00 | No |
| `classical_mstl_arima` (`MSTL(24,168)+ARIMA(2,0,1)`) | Classical Time-Series | 67.3867 | 101.3570 | +40.02 | 188.67 | 65.65 | No |

- **Total Evaluation Wall Runtime:** `199.46s` (`3.32` minutes on CPU, Python `3.12.16`).
- **Pre-Test Hyperparameter Selection ([`experiments/results/tuning_summary.json`](experiments/results/tuning_summary.json)):** `365`-day rolling history, lags `[24, 168, 336]` + origin-safe rolling stats, `max_leaf_nodes=31`, `learning_rate=0.1`, `max_iter=150`, `min_samples_leaf=20`, `l2_regularization=0.5` (validation MAE `56.1364` on `2012-11-06..2012-12-03`). See [`docs/EVALUATION.md`](docs/EVALUATION.md).

---

## Advanced Pre-Test Experiments

After completing the holdout evaluation, eight controlled diagnostic experiments were evaluated strictly on pre-test chronological folds (`Fold 1: 2012-10-09..2012-11-05`, `Fold 2: 2012-11-06..2012-12-03`) without tuning on or modifying the untouched December holdout. **None of the challengers replaced the production `HistGBR (TUNE-C4)` model.**

| Experiment ID | Category | Tested Hypothesis | Fold 1 MAE | Fold 2 MAE | Fold 2 RMSE | Production Decision |
|---|---|---|---:|---:|---:|---|
| **`EXP-BASE-C4`** | Benchmark | Current `HistGBR (TUNE-C4)` (`365d` rolling) | `49.9149` | `56.1364` | **`89.8529`** | **Retained (Production)** |
| `EXP-33-CAL` | Calendar Interactions | Explicit `workingday*hr`, `holiday*hr`, `season*hr` terms | `52.1050` | `57.8460` | `92.6736` | Rejected (trees split interactions natively) |
| `EXP-33-HISTWX` | Origin-Lagged Weather | Calendar interactions + `t-24h` & `24h` mean weather | `49.1016` | `55.1229` | `89.9709` | Not promoted (`+70%` runtime, flat RMSE, sensor coupling) |
| `EXP-34-RESCORR` | Residual Correction | Stage-2 `Ridge(alpha=500)` on `56d` OOF residuals | — | `56.8626` | `90.2257` | Rejected (worsened MAE & RMSE) |
| `EXP-35-PEAKW2` | Asymmetric Weighting | `2x` sample weights on training hours `>= q75` | — | `59.3913` | `92.8152` | Rejected (overfit warm-season peaks) |
| `EXP-35-Q60` | Quantile Adjustment | Quantile loss `q=0.60` (`1.5x` underprediction penalty) | — | `56.5456` | `92.7716` | Rejected (lowered underpred to `37.91%` but hurt MAE/RMSE) |
| `EXP-36-EQBLEND` | Equal-Weight Blend | Equal average (`0.33` HistGBR + `0.33` Naive + `0.33` MSTL) | `52.6211` | `63.6099` | `98.9805` | Rejected (pulled down by weaker baselines) |
| `EXP-36-OPTBLEND` | Optimized Blend | Fold-1 simplex blend (`0.75 HistGBR + 0.25 MSTL`) | `47.9428` | `57.6540` | `90.8518` | Rejected (improved Fold 1, degraded out-of-fold on Fold 2) |

Why `HistGBR (TUNE-C4)` was retained: every blending, residual-correction, interaction, peak-weighting, and quantile variant degraded Fold 2 RMSE or overall MAE, while `EXP-33-HISTWX` gained only `~1.0` MAE on pre-test folds at the cost of a `+70%` runtime increase (`24.46s` vs `14.41s`), flat Fold 2 RMSE (`89.97` vs `89.85`), and brittle coupling to historical weather telemetry.

<details>
<summary>Detailed Pre-Test Experiment Metrics, Residual Diagnostics & Temporal Shift Clarification</summary>

- **Full Experiment Table & Runtime (`reports/advanced_experiments/advanced_experiments.json`):**
  - `EXP-BASE-C4`: Fold 1 RMSE `83.9964`, Fold 2 Peak MAE `114.8635`, Underprediction `52.84%`, Runtime `14.41s`.
  - `EXP-33-CAL`: Fold 1 RMSE `86.1112`, Fold 2 Peak MAE `119.0630`, Underprediction `53.28%`, Runtime `16.52s`.
  - `EXP-33-HISTWX`: Fold 1 RMSE `82.8638`, Fold 2 Peak MAE `114.7667`, Underprediction `49.10%`, Runtime `24.46s`.
  - `EXP-34-RESCORR`: Fold 2 Peak MAE `115.8899`, Underprediction `54.48%`, Runtime `20.22s`.
  - `EXP-35-PEAKW2`: Fold 2 Peak MAE `122.0863`, Underprediction `56.12%`, Runtime `13.70s`.
  - `EXP-35-Q60`: Fold 2 Peak MAE `121.3046`, Underprediction `37.91%`, Runtime `13.11s`.
  - `EXP-36-EQBLEND`: Fold 1 RMSE `87.1664`, Fold 2 Peak MAE `122.3481`, Underprediction `38.81%`, Runtime `72.31s`.
  - `EXP-36-OPTBLEND`: Fold 1 RMSE `80.8130`, Fold 2 Peak MAE `117.6315`, Underprediction `41.19%`, Runtime `72.31s`.
- **In-Sample vs. Out-of-Sample Clarification ([`docs/OVERFITTING_AND_RESIDUAL_ANALYSIS.md`](docs/OVERFITTING_AND_RESIDUAL_ANALYSIS.md)):**
  - `21.5514` MAE (`RMSE 32.6102`, `n = 8,710`) reported in `reports/advanced_experiments/residual_analysis.json` is **strictly in-sample training fit** (`predict(X_tr)`) on the `365`-day window ending at `2012-11-05 23:00:00`—not chronological out-of-fold error. Out-of-sample generalization remains consistent across Fold 1 (`49.9149`), Fold 2 (`56.1364`), and holdout (`41.1099`).
- **Adversarial Validation (`ROC-AUC = 1.0`) Clarification ([`docs/DATA_QUALITY_AUDIT.md`](docs/DATA_QUALITY_AUDIT.md)):**
  - Classifying pre-test (`n = 16,385`) vs. December holdout (`n = 670`) on forecast-origin features yields 5-fold ROC-AUC `1.0000` purely from calendar indices (`day_of_year = 0.48644`, `yr = 0.00998`, `doy_sin = 0.00013`) isolating December 2012 (`yr=1`, `day_of_year >= 339`) and winter cooling (`temp` `0.5041 -> 0.3184`) with **zero target leakage**.
- **Complete Write-Up:** [`docs/ADVANCED_MODEL_IMPROVEMENTS.md`](docs/ADVANCED_MODEL_IMPROVEMENTS.md).

</details>

---

## Explainability and Uncertainty Methodology

- **Dynamic Model-Faithful Explanations:**
  - **`hist_gradient_boosting`:** Exact `shap.TreeExplainer` grouped into human-readable operational drivers (`Hourly Rhythm`, `Recent Same-Hour History`, `Recent Multi-Day Momentum`, `Day Type & Calendar`, `Time of Year & Trend`) with zero raw variable names shown to operators.
  - **`seasonal_naive_weekly`:** Exact `t - 168h` reference timestamp, fallback depth, and observed historical count.
  - **`classical_mstl_arima`:** Explicit additive decomposition (`Trend + Daily Seasonal + Weekly Seasonal + ARIMA Residual`) reconciled directly to each hourly forecast.
- **Empirical Prediction Intervals ([`src/mobility_demand/uncertainty/calibrator.py`](src/mobility_demand/uncertainty/calibrator.py)):** Hour-specific `[q10, q90]` residual quantiles fitted strictly on pre-test validation residuals (`2012-11-06..2012-12-03`, `78.51%` in-calibration coverage) achieved **`86.42%` out-of-sample 80% coverage** on the untouched December holdout (`mean width = 159.36` rentals/hr).
- **Perturbation Validation ([`reports/explanation_validation.json`](reports/explanation_validation.json)):** Across `27` checks on `2012-12-04`, `2012-12-14`, `2012-12-25`, and `2012-12-31`: **`14 PASS`**, **`8 FAIL`**, **`1 INCONCLUSIVE`**, **`4 INVALID_TEST`** (`63.6%` valid conclusive pass rate; calendar holiday counterfactuals `3/3`, `100%`).

<details>
<summary>Extended Explainability Design & Perturbation Audit Breakdown</summary>

- **Why Perturbation Categories Are Separated:** History-consistent checks rebuild all dependent lags (`lag_24h`, `lag_168h`, `lag_336h`) and rolling statistics via `build_features` so tree predictors do not receive inconsistent lag tuples. Isolated single-column probes are explicitly flagged `INVALID_TEST` (`4` checks) rather than hidden.
- **Detailed Methodology:** [`docs/explanation_method_writeup.md`](docs/explanation_method_writeup.md) and [`docs/EXPLANATION_VALIDATION.md`](docs/EXPLANATION_VALIDATION.md).

</details>

---

## Dashboard Screenshots

All three views below were captured from the live Streamlit application (`app/Home.py` and `app/pages/`):

![Forecast Explorer Dashboard](reports/screenshots/01_forecast_explorer.png)
*Forecast Explorer (`app/Home.py`): 24-hour demand profile with 80% empirical prediction band, live model selector, Expected Peak Hour KPI, plain-language explanation cards, and fleet staging schedule.*

![Model Laboratory Dashboard](reports/screenshots/02_model_laboratory.png)
*Model Laboratory (`app/pages/01_Model_Laboratory.py`): Untouched 28-day comparison across `hist_gradient_boosting`, `seasonal_naive_weekly`, and `classical_mstl_arima`, including runtime-vs-accuracy trade-offs and segmented holiday performance.*

![Explanation and Trust Center Dashboard](reports/screenshots/03_explanation_and_trust.png)
*Explanation & Trust Center (`app/pages/02_Explanation_and_Trust.py`): Feature availability contract catalog, out-of-sample 80% coverage metrics, and automated perturbation validation results.*

---

## Installation and Execution

### Prerequisites
- Python `3.12` (verified locally on `3.12.16`)
- [`uv`](https://docs.astral.sh/uv/) package manager

### 1. Install Locked Dependencies
Installs exact pinned runtime and development dependencies from `uv.lock` into an isolated virtual environment:

```powershell
uv sync --locked --dev
```

Optional: copy `.env.example` to `.env` if overriding default paths or seed (`MOBILITY_RANDOM_SEED=42`):

```powershell
Copy-Item .env.example .env
```

### 2. Launch the Interactive Dashboard
Starts the 3-page Streamlit operational interface (`app/Home.py` and `app/pages/`) using precomputed artifacts and on-demand day-ahead origin predictions:

```powershell
uv run streamlit run app/Home.py
```

### 3. Run the Untouched 28-Day Evaluation
Re-runs rolling day-ahead evaluation across all three model families (`2012-12-04..2012-12-31`), refits the pre-test residual calibrator, and refreshes `reports/model_comparison.csv` and `reports/evaluation_summary.json`:

```powershell
uv run python scripts/run_evaluation.py
```

<details>
<summary>Extended CLI Scripts (EDA, Tuning, Explanation Validation, Advanced Diagnostics & Troubleshooting)</summary>

Generate EDA summaries and diagnostic figures in `reports/figures/`:
```powershell
uv run python scripts/run_eda.py
```

Run the 14 chronological pre-test tuning configurations (`2012-11-06..2012-12-03`):
```powershell
uv run python scripts/run_tuning.py
```

Run counterfactual perturbation validation across sample normal and holiday dates:
```powershell
uv run python scripts/run_explanation_validation.py
```

Re-run Phase 3 adversarial validation, residual audit, and pre-test ablation experiments:
```powershell
uv run python scripts/run_adversarial_and_residual_analysis.py
uv run python scripts/run_advanced_experiments.py
```

**Troubleshooting:**
- **`data/raw/hour.csv` missing on fresh clone:** Run `uv run python scripts/download_data.py` before launching the dashboard or evaluation scripts.
- **Dashboard missing evaluation artifacts:** Run `uv run python scripts/run_evaluation.py` once to populate `artifacts/evaluation/`.

</details>

---

## Data Download and Validation

Downloads the immutable UCI Bike Sharing archive into `data/raw/` and verifies SHA-256 (`e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f` for `hour.csv`):

```powershell
uv run python scripts/download_data.py
```

Validates schema (`18` columns), chronological monotonicity, count invariants (`casual + registered == cnt`), duplicates (`0`), nulls (`0`), and missing hourly grid gaps (`165` documented gaps across `17,544` expected slots; `670` observed hours in the 28-day holdout), emitting [`reports/data_validation.json`](reports/data_validation.json):

```powershell
uv run python scripts/validate_data.py
```

---

## Data Leakage Prevention

- **Origin Contract ([`src/mobility_demand/features/contract.py`](src/mobility_demand/features/contract.py)):** Enforces `timestamp <= (D - 1) 23:00:00` via `assert_forecast_origin_integrity` and `LeakageError` across training and inference.
- **Excluded Target Columns:** Target-day `temp`, `atemp`, `hum`, `windspeed`, `weathersit`, `casual`, `registered`, and `cnt` never enter the target-day feature matrix.
- **Minimum Demand Lag (`>= 24h`):** Only `lag_24h`, `lag_48h`, `lag_72h`, `lag_168h`, `lag_336h` and strictly pre-origin rolling statistics are permitted.
- **Adversarial Leakage Suite ([`tests/leakage/test_leakage_prevention.py`](tests/leakage/test_leakage_prevention.py)):** Programmatically mutates target-day `cnt` and target-day weather across all three model families to verify zero prediction invariance breach, and verifies rejection of post-origin history and sub-24h lags. See [`docs/leakage_prevention.md`](docs/leakage_prevention.md).

---

## Testing and Security

Run the full automated unit, leakage, explainability, and Streamlit `AppTest` integration suite (`30` tests):

```powershell
uv run pytest
```

Check lint rules (`E`, `F`, `I`, `W`, `UP`, `B`) and formatting across all Python files:

```powershell
uv run ruff check .
uv run ruff format --check .
```

Verify environment dependency compatibility and run the repository-wide secret/hygiene scanner across all tracked files and commit diffs:

```powershell
uv pip check
uv run python scripts/security_audit.py
```

<details>
<summary>Verified QA Results, CI Configuration & Submission Checklists</summary>

- **Verified Local & Clean-Clone QA Results:**
  - `uv run ruff check .` -> `All checks passed!`
  - `uv run ruff format --check .` -> `87 files already formatted`
  - `uv pip check` -> `Checked 65 packages`, `All installed packages are compatible`
  - `uv run python scripts/security_audit.py` -> Passed across `117` tracked files (`0` secrets or forbidden raw binaries/env files)
  - `uv run pytest` -> `30 passed` (verified locally and inside an isolated temporary clean clone using `uv sync --locked --dev`)
- **CI Workflow ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):** Least-privilege `permissions: contents: read`; runs `uv sync --locked --dev`, `ruff check .`, `ruff format --check .`, package import smoke check, and `pytest` on `push` (`main`, `rap-assignment`) and `pull_request` (`main`). Note: remote GitHub Actions execution is pending resolution of the remote SHA-256 vs. local SHA-1 repository format blocker.
- **Audit Checklists:**
  - Original Engineering Checklist ([`docs/implementation_checklist.md`](docs/implementation_checklist.md)): `138` items (`118 VERIFIED`, `14 BLOCKED` on remote GitHub setup/push/PR/CI, `1 IMPLEMENTED`, `5 NOT STARTED`).
  - Phase 4 ML Readiness Checklist ([`docs/ADDITIONAL_ML_CHECKLIST.md`](docs/ADDITIONAL_ML_CHECKLIST.md)): `20` items (`19 VERIFIED`, `1 BLOCKED` on remote GitHub SHA-256 push).

</details>

---

## Repository Structure

```text
├── app/                         # Streamlit 3-page dashboard (Home.py, Model Laboratory, Trust Center) and chart/state helpers
├── artifacts/                   # Pre-test residual calibrator (.joblib), 28-day predictions (.parquet), and model placeholders
├── docs/                        # Architecture, leakage contract, audit reports, checklists, risk register, and demo script
├── reports/                     # Validation JSONs, EDA plots, 28-day comparison tables, screenshots, and Phase 3 outputs
├── scripts/                     # CLI entry points for data download/validation, EDA, tuning, evaluation, experiments, and audit
├── src/mobility_demand/         # Core installable package (data, features, models, forecasting, explainability, uncertainty, advisor)
├── tests/                       # Automated unit, leakage, explainability/uncertainty, and Streamlit AppTest integration suites
└── .github/                     # Least-privilege GitHub Actions CI workflow (ci.yml)
```

<details>
<summary>Detailed Directory Layout & Module Map</summary>

- `src/mobility_demand/config.py`: Centralized relative `ProjectConfig` paths and environment variable bindings.
- `src/mobility_demand/data/`: Dataset downloader, SHA-256 tracking (`loader.py`), schema/gap validator (`validation.py`).
- `src/mobility_demand/features/`: Origin contract (`contract.py`), calendar/cyclical features (`calendar.py`), causal gap-safe feature builder (`builder.py`).
- `src/mobility_demand/models/`: Common `BaseForecaster` interface (`base.py`), `SeasonalNaiveBaseline` (`baseline.py`), `HistGBRForecaster` (`gradient_boosting.py`), `ClassicalMSTLArimaForecaster` (`classical_forecaster.py`).
- `src/mobility_demand/forecasting/`: Chronological splits (`splits.py`), leak-free rolling evaluator (`rolling_origin.py`), unified package orchestrator (`prediction_service.py`).
- `src/mobility_demand/explainability/`: TreeSHAP, baseline lookup, and MSTL additive explanations with history-consistent perturbation checks.
- `src/mobility_demand/uncertainty/calibrator.py`: Pre-test quantile calibration & unusual-day advisories.
- `src/mobility_demand/recommendations/operator_advisor.py`: Aggregate fleet readiness and staffing windows.
- `experiments/results/`: 14 chronological tuning CSV/JSON outputs and [`experiments/EXPERIMENT_LOG.md`](experiments/EXPERIMENT_LOG.md).

</details>

---

## Reproducibility

- **Pinned Python & Lockfile:** Requires Python `>=3.12,<3.13`; all `65` runtime and dev packages are pinned via [`uv.lock`](uv.lock) and [`pyproject.toml`](pyproject.toml).
- **Deterministic Execution:** Fixed random seed (`MOBILITY_RANDOM_SEED=42`) governs both `HistGradientBoostingRegressor` fitting and TreeSHAP background sampling; `SeasonalNaiveBaseline` and `ClassicalMSTLArimaForecaster` are deterministic.
- **Clean-Clone Verified:** Tested from scratch in an isolated temporary clone with `uv sync --locked --dev`, fresh data download, validation, Ruff checks, security scan, and all `30` tests passing. See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

---

## Limitations and Future Improvements

- **Target Weather Exclusion:** Observed UCI weather (`temp`, `hum`, `windspeed`, `weathersit`) is intentionally omitted at origin `(D-1) 23:00:00`; severe unpredicted December storms (`weathersit=3`) degrade MAE to `95.30` with `+90.50` bias. Future production integration should ingest genuine *forecasted* 24h numerical weather feeds under strict `KNOWN_AT_ORIGIN_FORECAST` contracts.
- **Network-Level Demand Only:** Predictions represent city-wide hourly rental volume (`cnt`), not station-level dock imbalances or rebalancing truck routes.
- **Holiday-Eve Labeling:** UCI marks `2012-12-24` as `workingday=1, holiday=0`, causing the top three single-hour holdout errors (`369.32`–`405.42`). Adding a forecast-time `is_holiday_eve` calendar indicator is recommended for future model iterations without retroactively tuning on December 2012.
- **Sparse Holiday Samples & Timestamp Gaps:** Only `21` public holidays appear in 2011–2012 (`500` rows), and `165` historical hourly gaps remain untouched rather than synthetically filled. Full boundary analysis is in [`docs/limitations.md`](docs/limitations.md) and [`docs/DRIFT_MONITORING.md`](docs/DRIFT_MONITORING.md).

---

## Demo Video

- **Live Walkthrough Script:** [`docs/demo_script.md`](docs/demo_script.md) (normal working day, live model switch, public holiday comparison, and leakage guarantee).
- **Demo Video Status:** _Pending user recording — no demo URL has been supplied yet._

---

## License and Contribution

- **License:** Distributed under the [MIT License](LICENSE).
- **Development Workflow:** Development is tracked on branch `rap-assignment` targeting `main` via pull request, gated locally by `ruff check .`, `ruff format --check .`, `pytest`, and `scripts/security_audit.py`.
- **Publishing Note:** Remote push from local `sha1` history to `origin` is currently blocked by the empty GitHub repository advertising `object-format=sha256` (logged as `RSK-05` in [`docs/RISK_REGISTER.md`](docs/RISK_REGISTER.md)).
