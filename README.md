![Mobility Demand Modeling System](docs/assets/project_banner.svg)

# Mobility Demand Modeling System

**Explainable 24-Hour-Ahead Bike-Share Demand Forecasting & Operational Planning**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Package Manager uv](https://img.shields.io/badge/uv-locked-5A45FF)
![License MIT](https://img.shields.io/badge/License-MIT-green)

**Case Study Summary:** Every evening at `23:00:00`, operations coordinators must plan next-day fleet staging (`00:00–23:00`) without seeing tomorrow's weather. Using strictly pre-origin observations from the [UCI Bike Sharing hourly dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) (`17,379` rows, 2011–2012), this system generates joint 24-hour forecasts, model-faithful explanations, calibrated 80% uncertainty bands, and fleet readiness windows inside an interactive Streamlit application.

- **Untouched 28-Day Holdout (`2012-12-04`..`2012-12-31`, `670` observed hours):** `HistGradientBoosting (TUNE-C4)` achieves **`41.1099` MAE** / **`68.2840` RMSE** (`34.6%` lower MAE than Seasonal Naive `62.8776`, `82.1%` lower Holiday MAE on Christmas Day `35.34` vs `197.35`), **`86.42%`** out-of-sample 80% interval coverage, and **`199.46s`** combined CPU evaluation runtime across all three model families.
- **Quick Launch:** `uv sync --locked --dev`, `uv run python scripts/download_data.py`, and `uv run streamlit run app/Home.py`.

---

## Table of Contents

- [Why This Project Exists](#why-this-project-exists)
- [Model Reliability Card](#model-reliability-card)
- [Forecast Integrity Visual](#forecast-integrity-visual)
- [Forecasting Evidence Gallery](#forecasting-evidence-gallery)
- [What We Tried, What Failed, and What We Kept](#what-we-tried-what-failed-and-what-we-kept)
- [Design Decisions and Non-Goals](#design-decisions-and-non-goals)
- [System Design and Architecture](#system-design-and-architecture)
- [Dashboard Screenshots](#dashboard-screenshots)
- [Reproducibility Command Center](#reproducibility-command-center)
- [Data Leakage Prevention](#data-leakage-prevention)
- [Testing and Security](#testing-and-security)
- [Experiment Timeline](#experiment-timeline)
- [Repository Structure](#repository-structure)
- [Limitations and Future Improvements](#limitations-and-future-improvements)
- [Demo Video](#demo-video)
- [License and Contribution](#license-and-contribution)

---

## Why This Project Exists

Bike-share dispatchers decide each night how to stage fleet capacity and crew shifts before tomorrow's morning (`08:00`) and evening (`17:00–18:00`) commute peaks. Naive weekly baselines (`t - 168h`) break down on public holidays (`197.35` MAE on Christmas Day), univariate decomposition struggles with calendar regime changes (`67.3867` MAE), and many benchmark notebooks silently leak target-day observed weather measurements unavailable when schedules are locked at `23:00`.

This project delivers an end-to-end engineering alternative: leakage-locked 24-hour forecasting at `(D - 1) 23:00:00`, human-readable attributions faithful to whichever model is active, pre-test calibrated uncertainty bands, and verifiable perturbation diagnostics.

---

## Model Reliability Card

| Dimension | Verified Measurement / Specification | Source Artifact |
|---|---|---|
| **Selected Production Model** | `hist_gradient_boosting` (`TUNE-C4`: `365d` window, `lags=[24,168,336]+rolling`, `max_leaf_nodes=31`, `lr=0.1`, `max_iter=150`, `min_samples_leaf=20`, `l2=0.5`) | [`experiments/results/tuning_summary.json`](experiments/results/tuning_summary.json) |
| **Final Evaluation Period** | Untouched 28-day daily-refit holdout (`2012-12-04` to `2012-12-31`, origin `(D-1) 23:00:00`) | [`reports/evaluation_summary.json`](reports/evaluation_summary.json) |
| **Eligible Observations** | **`670`** observed hours across `672` predicted hourly slots (`2` genuine UCI dataset gaps on Dec 24 & Dec 25 never fabricated) | [`reports/model_comparison.csv`](reports/model_comparison.csv) |
| **Holdout Accuracy (`HistGBR`)** | **MAE `41.1099`** \| **RMSE `68.2840`** \| Bias `+10.79` \| Peak Hours (`08,17,18`) MAE **`84.17`** \| Christmas MAE **`35.34`** | [`reports/model_comparison.csv`](reports/model_comparison.csv) |
| **Baseline & Classical Benchmarks** | `seasonal_naive_weekly`: MAE `62.8776` / RMSE `110.1835` \| `classical_mstl_arima`: MAE `67.3867` / RMSE `101.3570` | [`reports/model_comparison.csv`](reports/model_comparison.csv) |
| **CPU Runtime & Hardware** | **`94.81s`** (`HistGBR` 28d daily refit; `2.51s` infer) \| **`199.46s` (`3.32 min`)** combined 3-model pipeline on CPU (`Python 3.12.16`, zero GPU) | [`docs/EVALUATION.md`](docs/EVALUATION.md) |
| **Empirical Uncertainty Coverage** | Pre-test calibration (`2012-11-06..12-03`): `78.51%` -> **Out-of-sample 80% coverage: `86.42%`** (`mean width = 159.36` rentals/hr) | [`reports/evaluation_summary.json`](reports/evaluation_summary.json) |
| **Perturbation Validation (`27` checks)** | **`14 PASS`** \| **`8 FAIL`** \| **`1 INCONCLUSIVE`** (tree plateau) \| **`4 INVALID_TEST`** (isolated raw probes) -> **`63.6%` (`14/22`) valid conclusive pass rate** (`3/3` holiday counterfactuals) | [`reports/explanation_validation.json`](reports/explanation_validation.json) |
| **Disclosed Failure Modes & Limits** | Severe unmodeled weather (`weathersit=3`: MAE `95.30`, `+90.50` bias), holiday-eve calendar encoding (`2012-12-24` top 3 errors `369.32–405.42`), high-demand shrinkage (`>=q75`: `64.1%` underprediction), city-wide aggregate demand only | [`docs/OVERFITTING_AND_RESIDUAL_ANALYSIS.md`](docs/OVERFITTING_AND_RESIDUAL_ANALYSIS.md) |

---

## Forecast Integrity Visual

Every prediction follows a single strict cutoff contract enforced programmatically by [`src/mobility_demand/features/contract.py`](src/mobility_demand/features/contract.py):

```mermaid
flowchart LR
    subgraph Allowed["Available at Origin t0 = (D - 1) 23:00:00"]
        Hist["Demand History (<= t0)<br/>lag_24h, lag_48h, lag_72h, lag_168h, lag_336h<br/>same_hour_rolling_mean_4w / std_4w<br/>recent_24h / 7d / 28d means & trend"]
        Cal["Known-Ahead Calendar for Day D<br/>hr, weekday, mnth, season, yr, day_of_year<br/>holiday, workingday, is_weekend<br/>sin/cos cyclical harmonics"]
    end

    subgraph Origin["Forecast Origin Gate"]
        Guard["assert_forecast_origin_integrity()<br/>Enforces max(history) <= t0 < min(target)"]
    end

    subgraph Target["Joint 24-Hour Target Vector (Day D)"]
        Pred["Simultaneous Predictions<br/>D 00:00 through D 23:00<br/>+ 80% Pre-Test Intervals<br/>+ Model-Faithful Explanation"]
    end

    subgraph Blocked["Structurally Excluded on Day D (Raises LeakageError)"]
        Forbid["FORBIDDEN_TARGET_OBSERVED_COLUMNS<br/>Target Weather: temp, atemp, hum, windspeed, weathersit<br/>Target Demand: casual, registered, cnt<br/>Sub-24h Lags & Same-Day Intraday Actuals"]
    end

    Hist --> Guard
    Cal --> Guard
    Guard --> Pred
    Forbid -. "Blocked at feature build & predict_day" .-> Guard
```

---

## Forecasting Evidence Gallery

All four figures below are generated reproducibly by [`scripts/generate_comparison_visuals.py`](scripts/generate_comparison_visuals.py) directly from stored evaluation, calibration, and explanation artifacts (`test_predictions_28d.parquet`, `pretest_residual_calibrator.joblib`, `model_comparison.csv`, `evaluation_summary.json`, `residual_analysis.json`, and `explanation_validation.json`) without modifying any model or artifact:

![Holdout Forecasts and 80 Percent Intervals](reports/figures/05_holdout_forecast_and_intervals.png)
*1. Actual vs. `HistGradientBoosting (TUNE-C4)` vs. `Seasonal Naive` (`t - 168h`) with 80% empirical prediction intervals across a normal December week (`Dec 10–16`) and Christmas week (`Dec 22–28`), highlighting Christmas Day (`Dec 25` MAE `35.34` vs `197.35` baseline).*

![Holdout Accuracy and Runtime Comparison](reports/figures/06_model_accuracy_and_runtime.png)
*2. Multi-metric untouched 28-day holdout comparison (Overall MAE, Overall RMSE, Peak-Hour `08,17,18` MAE, Holiday MAE) paired with 28-day daily-refit CPU runtime (`199.46s` combined pipeline).*

![Residual Distribution Hourly Profile and Peak Regimes](reports/figures/07_residual_and_peak_diagnostics.png)
*3. Holdout error behavior (`n = 670`): residual histogram (`mean bias = +10.79`), error concentration at morning/evening commute peaks (`08:00`, `17:00`, `18:00`), and demand-regime bias (`64.1%` underprediction rate during `>= q75` peak surges).*

![Grouped TreeSHAP Drivers and Counterfactual Audit](reports/figures/08_shap_and_perturbation_evidence.png)
*4. Model-faithful explanation evidence: grouped `TreeSHAP` daily attributions contrasting Normal Workday (`2012-12-04`) vs. Christmas Holiday (`2012-12-25`), alongside the 27-check counterfactual perturbation audit (`14 PASS`, `8 FAIL`, `1 INCONCLUSIVE`, `4 INVALID_TEST`; `3/3` holiday schedule shifts passed).*

---

## What We Tried, What Failed, and What We Kept

**Strict Separation:** All model screening, tuning, and Phase 3 ablations were evaluated exclusively on pre-test chronological windows (`<= 2012-12-03`). No pre-test challenger was promoted onto the untouched December holdout (`2012-12-04..2012-12-31`), and rejected experiments never altered final test metrics.

### Stage A — Classical Screening (`2012-11-27`..`2012-12-03`), Pre-Test Tuning (`2012-11-06`..`2012-12-03`) & Pipeline Engineering

| Attempt / Experiment | Scope | Measured Pre-Test Result | Disposition | Engineering Rationale |
|---|---|---|---|---|
| `Pure SARIMA(1,0,1)(1,1,1,24)` | Classical screening (7d) | MAE `72.13`, `104.52s` (~420s/28d) | **Rejected** | Convergence warnings, ignores `168h` weekly seasonality, high runtime |
| `Dynamic Harmonic ARIMAX(2,0,1)` | Classical screening (7d) | MAE `62.49`, RMSE `86.61`, `44.81s` | **Rejected** | Slower state-space MLE than `MSTL+ARIMA` |
| `MSTL(24,168) + ARIMA(2,0,1)` | Classical screening (7d) | **MAE `56.48`**, **RMSE `76.10`**, `16.52s` | **Kept (Model C)** | Captures daily + weekly seasonality cleanly within CPU budget |
| `Expanding`, `180d`, `90d`, `28d` windows (`TUNE-H1,H3-H5`) | Pre-test history length (28d) | MAE `59.37`, `61.21`, `63.19`, `65.50` | **Rejected** | Expanding retains stale 2011 growth drift (`+63%` YoY); `< 365d` drops annual cycle |
| `365d` rolling window (`TUNE-H2`) | Pre-test history length (28d) | **MAE `58.81`**, **RMSE `92.68`**, `44.95s` | **Kept** | Full annual cycle without multi-year level contamination |
| Intermediate lags `[24,168]` / `[24,48,168]` / `[24,48,72,168,336]` | Pre-test features (28d) | MAE `59.71` / `60.38` / `58.81` | **Rejected** | Noisy intermediate lags hurt splits vs. focused `[24,168,336]+rolling` |
| **`HistGBR TUNE-C4`** (`lags=[24,168,336]+rolling`, `leaf=31`, `lr=0.10`, `iter=150`, `l2=0.5`) | Pre-test tuning (14 runs) | **MAE `56.1364`**, **RMSE `89.8529`**, `23.22s` | **Kept (Production)** | Lowest pre-test validation MAE & RMSE; promoted to holdout |
| `O(N)` causal grid matrix refactor (`a3e56c4`) | Feature builder | `365d` single fit `4.15s`; `199.46s` full 28d pipeline | **Kept** | Eliminated $O(D \cdot N)$ dictionary rebuilding; numerically identical |
| History-consistent perturbation rebuild (`6d33360`) | Explanation validator | Valid conclusive rate `48.1% -> 63.6%` (`14/22`) | **Kept** | Rebuilds dependent rolling features via `build_features`; isolates invalid raw probes |

### Stage B — Phase 3 Pre-Test Multi-Fold Ablations (`Fold 1: 2012-10-09..11-05`, `Fold 2: 2012-11-06..12-03`)

| Experiment ID | Hypothesis Tested | Fold 1 MAE | Fold 2 MAE | Fold 2 RMSE | Disposition | Why |
|---|---|---:|---:|---:|---|---|
| **`EXP-BASE-C4`** | Production `HistGBR (TUNE-C4)` benchmark | `49.9149` | `56.1364` | **`89.8529`** | **Kept** | Lowest Fold 2 RMSE (`89.85`) and zero weather sensor coupling (`14.41s`) |
| `EXP-33-CAL` | Explicit `workingday*hr`, `holiday*hr`, `season*hr` terms | `52.1050` | `57.8460` | `92.6736` | **Rejected** | Trees already learn interactions natively; extra terms hurt both folds |
| `EXP-33-HISTWX` | Calendar interactions + `t-24h` & `24h` mean weather | `49.1016` | `55.1229` | `89.9709` | **Not Promoted** | Marginal `~1.0` MAE gain did not justify flat RMSE, `+70%` runtime (`24.46s`), and sensor coupling |
| `EXP-34-RESCORR` | Stage-2 `Ridge(alpha=500)` on `56d` OOF residuals | — | `56.8626` | `90.2257` | **Rejected** | Residuals stem from non-stationary weather/holidays rather than linear bias |
| `EXP-35-PEAKW2` | `2x` sample weight on training hours `>= q75` | — | `59.3913` | `92.8152` | **Rejected** | Overfit warm-season peaks (`Peak MAE 122.09` vs `114.86`) |
| `EXP-35-Q60` | Asymmetric quantile loss (`q=0.60`) | — | `56.5456` | `92.7716` | **Rejected** | Lowered underpred (`37.91%`), but degraded MAE, RMSE, and Peak MAE (`121.30`) |
| `EXP-36-EQBLEND` | Equal-weight blend (`0.33` HistGBR / Naive / MSTL) | `52.6211` | `63.6099` | `98.9805` | **Rejected** | Pulled down sharply by weaker baselines |
| `EXP-36-OPTBLEND` | Fold-1 simplex blend (`0.75 HistGBR + 0.25 MSTL`) | `47.9428` | `57.6540` | `90.8518` | **Rejected** | Improved Fold 1 in-fold weight fit, failed out-of-fold on Fold 2 (`5x` runtime `72.31s`) |

<details>
<summary>Extended Validation Diagnostics (In-Sample vs. Out-of-Sample & Temporal Shift Clarification)</summary>

- **In-Sample vs. Out-of-Sample Distinction ([`docs/OVERFITTING_AND_RESIDUAL_ANALYSIS.md`](docs/OVERFITTING_AND_RESIDUAL_ANALYSIS.md)):** `21.5514` training MAE (`RMSE 32.6102`, `n = 8,710`) in `reports/advanced_experiments/residual_analysis.json` is **strictly in-sample fit** (`predict(X_tr)`) on the `365`-day slice ending `2012-11-05 23:00`—not chronological out-of-fold validation. Chronological out-of-sample generalization holds cleanly across Fold 1 (`49.9149`), Fold 2 (`56.1364`), and holdout (`41.1099`).
- **Adversarial Validation (`ROC-AUC = 1.0`) Clarification ([`docs/DATA_QUALITY_AUDIT.md`](docs/DATA_QUALITY_AUDIT.md)):** Classifying pre-test (`n = 16,385`) vs. December holdout (`n = 670`) on forecast-origin features yields 5-fold ROC-AUC `1.0000` purely from calendar indices (`day_of_year = 0.48644`, `yr = 0.00998`, `doy_sin = 0.00013`) isolating consecutive December dates (`yr=1`, `day_of_year >= 339`) and winter cooling (`temp` `0.5041 -> 0.3184`) with **zero target leakage**.
- **Complete Reports:** [`docs/ADVANCED_MODEL_IMPROVEMENTS.md`](docs/ADVANCED_MODEL_IMPROVEMENTS.md) & [`experiments/EXPERIMENT_LOG.md`](experiments/EXPERIMENT_LOG.md).

</details>

---

## Design Decisions and Non-Goals

| Area | Concrete Engineering Decision | Explicit Non-Goal / Boundary |
|---|---|---|
| **Deployment Scope** | Offline, reproducible CLI + Streamlit workbench backed by immutable CSV/Parquet artifacts | **Non-goal:** Not a live commercial dispatch API connected to real-time dock telemetry or routing trucks. |
| **Weather Policy** | Excludes target-day UCI observed weather (`temp`, `hum`, `windspeed`, `weathersit`) at `(D-1) 23:00` | Does **not** claim oracle weather accuracy; severe unpredicted storms stay flagged as residual risk. |
| **Explainability** | Model-faithful `TreeSHAP`, `t-168h` lookup, and MSTL additive decomposition (`<= 1e-2` reconciliation) | **Non-causal:** Attributions and perturbations audit statistical regressor behavior, not real-world causality. |
| **Uncertainty** | Pre-test residual `[q10, q90]` intervals (`78.51%` in-calibration -> `86.42%` holdout coverage) | Empirical bands communicate historical variance rather than distribution-free coverage guarantees. |
| **Fairness Audit** | Audited 18-column UCI schema for demographic/PII absence (`0` personal fields) | City-wide aggregate counts (`cnt`) do not support rider-level or neighborhood demographic fairness audits. |

---

## System Design and Architecture

The implemented architecture strictly separates **offline tuning/evaluation (`scripts/run_tuning.py`, `run_evaluation.py`)** from **runtime single-day serving (`prediction_service.py`)** and **Streamlit UI presentation (`app/`)**, grounded in actual code paths:
- Full as-built architecture specification: [`docs/SYSTEM_DESIGN.md`](docs/SYSTEM_DESIGN.md)
- Chronological build history: [`docs/DEVELOPMENT_HISTORY.md`](docs/DEVELOPMENT_HISTORY.md)
- Forecasting & validation methodology: [`docs/methodology.md`](docs/methodology.md)

### High-Level As-Built Architecture

```mermaid
flowchart TB
    subgraph Ingest["Data Ingestion & Chronological Splits"]
        Raw["data/raw/hour.csv"] --> Loader["data/loader.py & validation.py"]
        Loader --> Splits["forecasting/splits.py<br/>pre_test_df vs 28d Holdout"]
    end

    subgraph Offline["Offline Tuning, Calibration & 28d Holdout"]
        Splits -->|"pre_test <= 2012-12-03"| Tune["scripts/run_tuning.py (TUNE-C4)<br/>+ ResidualCalibrator.fit()"]
        Splits -->|"test 2012-12-04..12-31"| Eval["scripts/run_evaluation.py<br/>rolling_origin.py + metrics.py"]
        Tune -->|"tuning_summary.json"| Eval
        Eval --> Artifacts["artifacts/evaluation/ & reports/"]
    end

    subgraph Runtime["Runtime Single-Day Forecast Service (prediction_service.py)"]
        Splits --> Gate["features/contract.py<br/>origin = (D-1) 23:00:00"]
        Gate --> Feat["features/builder.py & calendar.py"]
        Feat --> Models["HistGBR | SeasonalNaive | MSTL+ARIMA"]
        Models --> XAI["explainability/<br/>TreeSHAP / Lookup / MSTL"]
        Models --> Cal["uncertainty/calibrator.py<br/>80% Intervals + Alerts"]
        XAI --> Pert["validation.py (HistGBR probes)"]
        XAI --> Adv["recommendations/operator_advisor.py"]
        Cal --> Adv
    end

    subgraph UI["Streamlit Presentation (app/)"]
        State["components/state.py & charts.py"]
        Pages["Home.py | 01_Model_Laboratory.py | 02_Explanation_and_Trust.py"]
        State --> Pages
    end

    Artifacts --> State
    Runtime -->|"DayForecastPackage"| State
```

### Runtime Forecast Generation Sequence

```mermaid
sequenceDiagram
    actor Ops as Operations Coordinator
    participant UI as app/Home.py
    participant State as components/state.py
    participant Svc as prediction_service.py
    participant Contract as splits & contract.py
    participant Model as Selected BaseForecaster
    participant XAI as explainability/
    participant Cal as ResidualCalibrator
    participant Adv as operator_advisor.py

    Ops->>UI: Select target_date & model_key
    UI->>State: get_day_forecast_package(target_date, model_key)
    State->>Svc: create_forecast_package_for_day(df, target_date, model, calibrator)
    Svc->>Contract: get_forecast_origin(target_date) -> (D-1) 23:00:00
    Svc->>Svc: Slice history <= origin (target actuals & weather excluded)
    Svc->>Model: fit(history, origin) & predict_day(history, target_date, origin)
    Model-->>Svc: ForecastOutput (24 hourly predictions)
    Svc->>XAI: generate_model_explanation(model, forecast, history, target_date)
    XAI-->>Svc: DailyForecastExplanation (TreeSHAP / Lookup / MSTL)
    Svc->>Cal: assess_target_day(history, target_date, origin, predictions)
    Cal-->>Svc: DayReliabilityAssessment (80% intervals + unusual-day alert)
    Svc->>Adv: generate_operational_recommendations(predictions, explanation, reliability)
    Adv-->>Svc: OperationalRecommendation (aggregate staging plan)
    Svc-->>UI: DayForecastPackage (actual_hourly joined post-hoc if historical)
```

<details>
<summary>Model Evaluation Flow & Architecture Deep-Dive Links (Mermaid)</summary>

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

See [`docs/SYSTEM_DESIGN.md`](docs/SYSTEM_DESIGN.md) for all 6 system architecture diagrams, artifact mappings, security boundaries, and failure-handling behavior.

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

## Reproducibility Command Center

Requires Python `3.12` (verified on `3.12.16`) and [`uv`](https://docs.astral.sh/uv/). Terminal recording tools (`vhs`, `asciinema`, `svg-term`) are absent locally; every copy-pasteable command below is verified directly against `pyproject.toml` and `scripts/`:

| Task | Command | Expected Output / Verification |
|---|---|---|
| **Install Locked Env** | `uv sync --locked --dev` | Installs `65` pinned packages cleanly from `uv.lock` |
| **Download Dataset** | `uv run python scripts/download_data.py` | Saves `data/raw/hour.csv` & verifies archive SHA-256 |
| **Validate Data** | `uv run python scripts/validate_data.py` | Verifies `17,379` rows, `0` nulls/dups, `165` gaps -> `reports/data_validation.json` |
| **Run Test Suite** | `uv run pytest` | Executes `30` unit, leakage, explainability & Streamlit `AppTest` checks |
| **Run 28d Evaluation** | `uv run python scripts/run_evaluation.py` | Runs all 3 daily-refit models (`~199s`) -> `reports/model_comparison.csv` |
| **Validate Explanations** | `uv run python scripts/run_explanation_validation.py` | Runs `27` counterfactual checks -> `reports/explanation_validation.json` |
| **Regenerate Gallery** | `uv run python scripts/generate_comparison_visuals.py` | Builds figures `05..08` in `reports/figures/` from saved artifacts |
| **Lint, Format & Audit** | `uv run ruff check .` / `uv run ruff format --check .` / `uv run python scripts/security_audit.py` | Verifies code style, formatting, and zero tracked secrets |
| **Launch Dashboard** | `uv run streamlit run app/Home.py` | Starts 3-page operational UI on local browser port `8501` |

### Core Reproduction Blocks

Install dependencies and acquire + validate the immutable UCI dataset:

```powershell
uv sync --locked --dev
```

```powershell
uv run python scripts/download_data.py
```

```powershell
uv run python scripts/validate_data.py
```

Run automated tests, evaluation, explanation validation, and start the Streamlit UI:

```powershell
uv run pytest
```

```powershell
uv run python scripts/run_evaluation.py
```

```powershell
uv run python scripts/run_explanation_validation.py
```

```powershell
uv run streamlit run app/Home.py
```

<details>
<summary>Extended CLI Scripts, Tuning, Phase 3 Diagnostics & Troubleshooting</summary>

```powershell
Copy-Item .env.example .env
```

```powershell
uv run python scripts/run_eda.py
```

```powershell
uv run python scripts/run_tuning.py
```

```powershell
uv run python scripts/generate_comparison_visuals.py
```

```powershell
uv run python scripts/run_adversarial_and_residual_analysis.py
```

```powershell
uv run python scripts/run_advanced_experiments.py
```

**Troubleshooting:**
- **`data/raw/hour.csv` missing on fresh clone:** Run `uv run python scripts/download_data.py` before evaluation scripts or Streamlit startup.
- **Dashboard missing evaluation artifacts:** Run `uv run python scripts/run_evaluation.py` once to populate `artifacts/evaluation/`.
- **Dependency compatibility check:** Run `uv pip check`. See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

</details>

---

## Data Leakage Prevention

- **Origin Contract ([`src/mobility_demand/features/contract.py`](src/mobility_demand/features/contract.py)):** Enforces `timestamp <= (D - 1) 23:00:00` via `assert_forecast_origin_integrity` and `LeakageError` across training and inference.
- **Excluded Target Columns:** Target-day `temp`, `atemp`, `hum`, `windspeed`, `weathersit`, `casual`, `registered`, and `cnt` never enter the target-day feature matrix.
- **Minimum Demand Lag (`>= 24h`):** Only `lag_24h`, `lag_48h`, `lag_72h`, `lag_168h`, `lag_336h` and strictly pre-origin rolling statistics are permitted.
- **Adversarial Leakage Suite ([`tests/leakage/test_leakage_prevention.py`](tests/leakage/test_leakage_prevention.py)):** Mutates target-day `cnt` and target weather across all three models to verify prediction invariance and rejection of post-origin history or sub-24h lags. See [`docs/leakage_prevention.md`](docs/leakage_prevention.md).

---

## Testing and Security

```powershell
uv run ruff check .
```

```powershell
uv run ruff format --check .
```

```powershell
uv pip check
```

```powershell
uv run python scripts/security_audit.py
```

<details>
<summary>Full QA Results, CI Workflow & Audited Readiness Checklists</summary>

- **Verified Local, Clean-Clone & Remote CI Results:**
  - `uv run ruff check .` -> `All checks passed!`
  - `uv run ruff format --check .` -> `89 files already formatted`
  - `uv pip check` -> `Checked 65 packages`, `All installed packages are compatible`
  - `uv run python scripts/security_audit.py` -> `0` secrets or forbidden files across full Git history
  - `uv run pytest` -> `30 passed` locally, in isolated clean-clone verification (`uv sync --locked --dev`), and in GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml) with `permissions: contents: read`; `main` merged CI run `47472758833` passed `success`)
- **Preserved Audit Checklists:**
  - Original Engineering Checklist ([`docs/implementation_checklist.md`](docs/implementation_checklist.md)): `138` items (`118 VERIFIED`, `14 BLOCKED` logged prior to SHA-1 GitHub setup, `1 IMPLEMENTED`, `5 NOT STARTED`).
  - Phase 4 ML Readiness Checklist ([`docs/ADDITIONAL_ML_CHECKLIST.md`](docs/ADDITIONAL_ML_CHECKLIST.md)): `20` items (`19 VERIFIED`, `1 BLOCKED` logged prior to SHA-1 publish).

</details>

---

## Experiment Timeline

Authentic commit-to-milestone chronology preserved on `main` via merge commit [`effd848`](https://github.com/rohitam26/mobility-demand-modeling-system/commit/effd848d7d4a9b64a92f495d1825d2c7d78871e4) (`PR #1`):

| Stage | Genuine Commits | Key Delivered Milestones |
|---|---|---|
| **1. Foundation & Data** | [`0258458`](https://github.com/rohitam26/mobility-demand-modeling-system/commit/025845838382fe01dbadcfc3b0086a7e4bbe9029), [`dc6c6d0`](https://github.com/rohitam26/mobility-demand-modeling-system/commit/dc6c6d074faf2b67becbed7646008c617b904b2f), [`786dcca`](https://github.com/rohitam26/mobility-demand-modeling-system/commit/786dcca62ba3ea56ed4a7b55dd5c2e96c67b6a82) | Locked `uv` environment, UCI download/validation (`165` gap audit), EDA figures, `(D-1) 23:00` origin contract & leakage tests |
| **2. Models & Speedup** | [`f38ba66`](https://github.com/rohitam26/mobility-demand-modeling-system/commit/f38ba667f107480b3a6eaf55e742f90ce6e4678c), [`a3e56c4`](https://github.com/rohitam26/mobility-demand-modeling-system/commit/a3e56c47bf4c2d921c8bc7df2d4d71af735207e8) | `SeasonalNaiveBaseline`, `HistGBRForecaster`, `ClassicalMSTLArimaForecaster` & $O(N)$ causal feature matrix refactor |
| **3. Eval, XAI & Uncertainty** | [`5bd5eb0`](https://github.com/rohitam26/mobility-demand-modeling-system/commit/5bd5eb0eaadf1a544bd4f5cb7f796e1d584d0d53), [`505431d`](https://github.com/rohitam26/mobility-demand-modeling-system/commit/505431d5adeba0949f9019b515693d0c7297dcde), [`90e21ca`](https://github.com/rohitam26/mobility-demand-modeling-system/commit/90e21cace9d051ec46b6c8c7250dba25c65692c8), [`6d33360`](https://github.com/rohitam26/mobility-demand-modeling-system/commit/6d333609f0f9fc25f74337ae36a9ae308c3d1e90) | 14 pre-test tuning runs (`TUNE-C4`), 28d evaluation (`41.1099` MAE), TreeSHAP, `86.42%` interval coverage & perturbation remediation |
| **4. Operations Dashboard** | [`2fa103b`](https://github.com/rohitam26/mobility-demand-modeling-system/commit/2fa103bfcf0149a405b4ebf7e74ea8c1bbf5037f), [`e0f5710`](https://github.com/rohitam26/mobility-demand-modeling-system/commit/e0f5710c35da65af9899d21990a75a5107264ff9), [`178538e`](https://github.com/rohitam26/mobility-demand-modeling-system/commit/178538e333eda84472f0eb48fec53c70d8cbc21b) | 3-page Streamlit UI (`Home.py`, `Model Laboratory`, `Explanation & Trust`), dynamic model switching & `AppTest` suite |
| **5. Phase 3–4 Audit** | [`d01a7c9`](https://github.com/rohitam26/mobility-demand-modeling-system/commit/d01a7c9bb800ee7d9cfa58993bb6bf497e7fbc08), [`879a7c4`](https://github.com/rohitam26/mobility-demand-modeling-system/commit/879a7c4b9e93d1b705595071a5bd789c6e2ec9f0), [`43881bf`](https://github.com/rohitam26/mobility-demand-modeling-system/commit/43881bfd08b43d794813fb466460539999fd479c) | Adversarial validation, segmented residual audit, 8 multi-fold pre-test ablations & production readiness docs |
| **6. CI, Security & Showcase** | [`24787d4`](https://github.com/rohitam26/mobility-demand-modeling-system/commit/24787d4069bed1ff40daaa6b61a5b215f2664f37), [`f79f10c`](https://github.com/rohitam26/mobility-demand-modeling-system/commit/f79f10ceb62449ef4f0242944f7c313c38967da5), [`a0988bc`](https://github.com/rohitam26/mobility-demand-modeling-system/commit/a0988bc31f540a5ae62abe09c2ee47ec0f0b0a19), [`0cf7900`](https://github.com/rohitam26/mobility-demand-modeling-system/commit/0cf79008a1989979819e2641c66cf015fff25aab), [`185529b`](https://github.com/rohitam26/mobility-demand-modeling-system/commit/185529b2174b00d7c1c898282f58e811515336cf), [`effd848`](https://github.com/rohitam26/mobility-demand-modeling-system/commit/effd848d7d4a9b64a92f495d1825d2c7d78871e4) | Full-history secret audit, least-privilege CI, audited checklists, screenshots, visual gallery & PR #1 merge into `main` |

Full commit-by-commit evidence is in [`docs/DEVELOPMENT_HISTORY.md`](docs/DEVELOPMENT_HISTORY.md).

---

## Repository Structure

```text
├── app/                         # Streamlit 3-page dashboard (Home.py, Model Laboratory, Trust Center) and chart/state helpers
├── artifacts/                   # Pre-test residual calibrator (.joblib), 28-day predictions (.parquet), and model placeholders
├── docs/                        # Architecture, development history, audit reports, checklists, SVG banner, and demo script
├── reports/                     # Validation JSONs, EDA & evidence gallery figures, screenshots, and Phase 3 outputs
├── scripts/                     # CLI entry points for data download/validation, EDA, tuning, evaluation, plotting, and audit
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

## Limitations and Future Improvements

- **Target Weather Exclusion:** Observed UCI weather (`temp`, `hum`, `windspeed`, `weathersit`) is intentionally omitted at `(D-1) 23:00:00`; severe unpredicted December storms (`weathersit=3`) degrade MAE to `95.30` with `+90.50` bias. Future integration should ingest genuine *forecasted* 24h numerical weather feeds under strict `KNOWN_AT_ORIGIN_FORECAST` contracts.
- **Network-Level Demand Only:** Predictions represent city-wide hourly rental volume (`cnt`), not station-level dock imbalances or rebalancing truck routes.
- **Holiday-Eve Labeling:** UCI marks `2012-12-24` as `workingday=1, holiday=0`, causing the top three single-hour holdout errors (`369.32`–`405.42`). Adding a forecast-time `is_holiday_eve` indicator is recommended for future iterations without retroactively tuning on December 2012.
- **Sparse Holiday Samples & Timestamp Gaps:** Only `21` public holidays appear in 2011–2012 (`500` rows), and `165` historical hourly gaps remain untouched rather than synthetically filled. Full boundary analysis is in [`docs/limitations.md`](docs/limitations.md) and [`docs/DRIFT_MONITORING.md`](docs/DRIFT_MONITORING.md).

---

## Demo Video

- **Required Live Walkthrough Script:** [`docs/demo_script.md`](docs/demo_script.md) covering normal day, predicted vs. actual, baseline switching, public holiday comparison, model comparison, explanation & perturbation validation, and leakage guarantees.
- **Demo Video Status:** _Pending user recording — no demo URL has been supplied yet._

---

## License and Contribution

- **License:** Distributed under the [MIT License](LICENSE).
- **Development Workflow:** Features develop on `rap-assignment` and merge into `main` via pull request preserving full commit history, gated by [`ci.yml`](.github/workflows/ci.yml) (`ruff check .`, `ruff format --check .`, `pytest`, and `scripts/security_audit.py`).
