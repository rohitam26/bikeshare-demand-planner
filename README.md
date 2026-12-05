![Mobility Demand Modeling System: Leakage-Free 24-Hour-Ahead Bike-Share Forecasting](docs/assets/project_banner.svg)

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Package Manager uv](https://img.shields.io/badge/uv-locked-5A45FF)
![License MIT](https://img.shields.io/badge/License-MIT-green)

**Overview:** An offline, leakage-free 24-hour-ahead bike-share demand forecasting and operations decision-support system built on the [UCI Bike Sharing hourly dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) (`17,379` rows, 2011–2012). Every evening at `23:00:00`, the system emits joint next-day hourly predictions (`00:00–23:00`), model-faithful explanations, pre-test calibrated 80% uncertainty bands, and fleet staging guidance inside a 3-page Streamlit application.

| Highlight Metric (Untouched 28-Day Holdout: `2012-12-04` to `2012-12-31`, `670` Observed Hours) | Verified Result |
|---|---|
| **Selected Production Model (`hist_gradient_boosting`, `TUNE-C4`)** | **`41.1099` MAE** \| **`68.2840` RMSE** (`-34.6%` MAE vs. Seasonal Naive `62.8776`) |
| **Public Holiday Accuracy (`2012-12-25` Christmas Day)** | **`35.34` MAE** (`-82.1%` vs. Seasonal Naive `197.35` MAE) |
| **Out-of-Sample 80% Prediction Interval Coverage** | **`86.42%`** (`mean width = 159.36` rentals/hr; pre-test calibration `78.51%`) |
| **End-to-End 28-Day Evaluation CPU Runtime** | **`199.46s` (`3.32 min`)** across all 3 models (`Python 3.12.16`, zero GPU) |

**Quick Launch:** `uv sync --locked --dev`, `uv run python scripts/download_data.py`, and `uv run streamlit run app/Home.py`.

---

## Table of Contents

- [Problem Statement and Forecasting Objective](#problem-statement-and-forecasting-objective)
- [Key Capabilities](#key-capabilities)
- [Verified Model Performance](#verified-model-performance)
- [System Architecture](#system-architecture)
- [Forecasting Methodology](#forecasting-methodology)
- [Model Comparison and Pre-Test Ablations](#model-comparison-and-pre-test-ablations)
- [Explainability and Uncertainty](#explainability-and-uncertainty)
- [Selected Visual Evidence](#selected-visual-evidence)
- [Installation and Execution](#installation-and-execution)
- [Data and Validation](#data-and-validation)
- [Testing and Engineering Quality](#testing-and-engineering-quality)
- [Project Structure](#project-structure)
- [Reproducibility](#reproducibility)
- [Limitations and Non-Goals](#limitations-and-non-goals)
- [License](#license)

---

## Problem Statement and Forecasting Objective

City bike-share operations coordinators must allocate fleet capacity and morning/evening redistribution shifts before midnight for the next operating day (`08:00` morning rush and `17:00–18:00` evening commute). Conventional benchmarks break down under real operational constraints: weekly seasonal baselines (`t - 168h`) overpredict public holidays severely (`197.35` MAE on Christmas Day), classical univariate decomposition struggles with sharp calendar shifts (`67.3867` MAE), and many notebooks quietly evaluate using target-day weather measurements unavailable at decision time.

This project enforces strict **single-origin day-ahead prediction** at $t_0(D) = (D - 1)\ 23{:}00{:}00$, pairing accurate hourly curves with model-faithful explanations, pre-test empirical prediction intervals, and automated counterfactual/leakage tests.

---

## Key Capabilities

- **Three Comparable Model Families:** `HistGBRForecaster` (`HistGradientBoostingRegressor`), `SeasonalNaiveBaseline` (`t - 168h`), and `ClassicalMSTLArimaForecaster` (`MSTL(24, 168) + ARIMA(2, 0, 1)`) sharing a single `BaseForecaster` contract.
- **Structural Leakage Guards:** Target-day weather (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) and target counts (`casual`, `registered`, `cnt`) raise `LeakageError` if supplied on day $D$; all demand lags are $\ge 24\text{h}$.
- **Gap-Safe Feature Engineering:** Retains all `165` historical missing timestamps in `hour.csv` without synthetic target imputation; lags resolve deterministically prior to `forecast_origin`.
- **Model-Faithful Explainability & Perturbation Audit:** Dynamically switches between grouped `TreeSHAP`, `t - 168h` lookup traces, and MSTL additive decomposition (`<= 1e-2` reconciliation), audited via history-consistent perturbation checks.
- **Responsive 3-Page Streamlit Dashboard:** `Forecast Explorer`, `Model Laboratory`, and `Explanation and Trust` styled cleanly with centralized tokens ([`docs/DESIGN_SYSTEM.md`](docs/DESIGN_SYSTEM.md)).

---

## Verified Model Performance

Final holdout evaluation on `2012-12-04` to `2012-12-31` (`28` daily rolling origins, `refit_every_n_days=1`, `670` observed ground-truth hours across `672` hourly slots; source: [`reports/model_comparison.csv`](reports/model_comparison.csv) & [`reports/evaluation_summary.json`](reports/evaluation_summary.json)):

| Model | Family | MAE | RMSE | Peak (`08,17,18`) MAE | Holiday MAE (`Dec 25`) | Train (s) | Infer (s) | Wall (s) | Selected |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`hist_gradient_boosting`** (`TUNE-C4`) | Feature-Based ML | **41.1099** | **68.2840** | **84.17** | **35.34** | 91.94 | 2.51 | 94.81 | **Yes** |
| `seasonal_naive_weekly` (`t - 168h`) | Seasonal Baseline | 62.8776 | 110.1835 | 134.58 | 197.35 | 0.02 | 1.58 | 2.00 | No |
| `classical_mstl_arima` (`MSTL(24,168)+ARIMA`) | Classical Series | 67.3867 | 101.3570 | 129.24 | 188.67 | 65.04 | 0.25 | 65.65 | No |

- **Hardware Footprint (CPU-Only):** Measured on `Python 3.12.16` (Intel64 CPU, zero GPU/VRAM required). Combined 28-day backtest + pre-test calibration wall time is **`199.46s` (`3.32 min`)**; serialized evaluation artifacts occupy `< 40 KB` (`test_predictions_28d.parquet` `35.4 KB`, `pretest_residual_calibrator.joblib` `1.0 KB`). See [`docs/EVALUATION.md`](docs/EVALUATION.md).

---

## System Architecture

The codebase cleanly separates offline tuning/evaluation (`scripts/run_tuning.py`, `run_evaluation.py`) from runtime single-day prediction packaging (`prediction_service.py`) and the 3-page Streamlit UI (`app/`). Complete specifications are in [`docs/SYSTEM_DESIGN.md`](docs/SYSTEM_DESIGN.md), UI tokens in [`docs/DESIGN_SYSTEM.md`](docs/DESIGN_SYSTEM.md), chronological build commits in [`docs/DEVELOPMENT_HISTORY.md`](docs/DEVELOPMENT_HISTORY.md), and methodology in [`docs/methodology.md`](docs/methodology.md).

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
        State["components/state.py, charts.py & theme.py"]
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

---

## Forecasting Methodology

Every prediction obeys a single origin gate enforced by [`src/mobility_demand/features/contract.py`](src/mobility_demand/features/contract.py) and tested in [`tests/leakage/test_leakage_prevention.py`](tests/leakage/test_leakage_prevention.py):

```mermaid
flowchart LR
    subgraph Allowed["Available at Origin t0 = (D - 1) 23:00:00"]
        Hist["Demand History (<= t0)<br/>lag_24h, lag_48h, lag_72h, lag_168h, lag_336h<br/>same_hour_rolling_mean_4w / std_4w<br/>recent_24h / 7d / 28d means & trend"]
        Cal["Known-Ahead Calendar for Day D<br/>hr, weekday, mnth, season, yr, day_of_year<br/>holiday, workingday, is_weekend, harmonics"]
    end

    Guard["assert_forecast_origin_integrity()<br/>max(history) <= t0 < min(target)"]
    Pred["Joint 24-Hour Target Predictions<br/>D 00:00..23:00 + 80% Band"]
    Blocked["FORBIDDEN_TARGET_OBSERVED_COLUMNS<br/>temp, atemp, hum, windspeed, weathersit<br/>casual, registered, cnt & sub-24h lags"]

    Hist --> Guard
    Cal --> Guard
    Guard --> Pred
    Blocked -. "Blocked (LeakageError)" .-> Guard
```

<details>
<summary>Pre-Test Tuning Configuration & O(N) Matrix Optimization (`2012-11-06` to `2012-12-03`)</summary>

- **Selected Configuration ([`experiments/results/tuning_summary.json`](experiments/results/tuning_summary.json)):** `365`-day rolling training window (outperforming Expanding `59.37`, `180d` `61.21`, `90d` `63.19`, `28d` `65.50` by discarding stale 2011 growth drift), lags `[24, 168, 336]` + rolling statistics (`56.28` vs `[24, 168]` `59.71`), `max_leaf_nodes=31`, `learning_rate=0.10`, `max_iter=150`, `min_samples_leaf=20`, `l2_regularization=0.5` (`56.1364` validation MAE).
- **Linear-Time Causal Matrix Builder:** Refactored `build_training_dataset` from $O(D \cdot N)$ repeated frame slicing to an $O(N)$ causal dense hourly grid (`365d` single fit `4.15s`), verified numerically identical to `build_features`. See [`experiments/EXPERIMENT_LOG.md`](experiments/EXPERIMENT_LOG.md).

</details>

---

## Model Comparison and Pre-Test Ablations

**Pre-Test vs. Holdout Isolation:** Classical formulation screening (`2012-11-27..12-03`), hyperparameter tuning (`2012-11-06..12-03`), and eight Phase 3 ablations (`Fold 1: 2012-10-09..11-05`, `Fold 2: 2012-11-06..12-03`) ran strictly on pre-test history. **None of the rejected challengers replaced `HistGBR (TUNE-C4)` or touched the December holdout.**

| Experiment / Candidate | Pre-Test Scope | Fold 1 / 7d MAE | Fold 2 / 28d MAE | Fold 2 RMSE | Disposition & Rationale |
|---|---|---:|---:|---:|---|
| **`EXP-BASE-C4` (`HistGBR TUNE-C4`)** | Fold 1 & Fold 2 benchmark | `49.9149` | `56.1364` | **`89.8529`** | **Kept** — best RMSE & zero sensor coupling |
| `Pure SARIMA` / `Harmonic ARIMAX` | 7d classical screening | `72.13` / `62.49` | — | — | **Rejected** — `104.52s` / `44.81s` runtime vs. `MSTL+ARIMA` (`56.48`, `16.52s`) |
| `EXP-33-CAL` (Calendar interactions) | Fold 1 & Fold 2 | `52.1050` | `57.8460` | `92.6736` | **Rejected** — redundant with tree splits |
| `EXP-33-HISTWX` (Origin-lagged weather) | Fold 1 & Fold 2 | `49.1016` | `55.1229` | `89.9709` | **Not promoted** — flat RMSE, `+70%` runtime (`24.46s`), sensor coupling |
| `EXP-34-RESCORR` (Stage-2 `Ridge`) | Fold 2 (`56d` OOF) | — | `56.8626` | `90.2257` | **Rejected** — errors are non-linear weather/holiday shocks |
| `EXP-35-PEAKW2` (`2x` peak weights) | Fold 2 | — | `59.3913` | `92.8152` | **Rejected** — overfit warm peaks (`Peak MAE 122.09`) |
| `EXP-35-Q60` (`q=0.60` quantile loss) | Fold 2 | — | `56.5456` | `92.7716` | **Rejected** — lowered underpred (`37.91%`), worsened MAE & RMSE |
| `EXP-36-EQBLEND` / `EXP-36-OPTBLEND` | Fold 1 & Fold 2 | `52.62` / `47.94` | `63.61` / `57.65` | `98.98` / `90.85` | **Rejected** — `OPTBLEND` failed out-of-fold on Fold 2 (`5x` runtime `72.31s`) |

<details>
<summary>In-Sample vs. Out-of-Sample Fit, Adversarial Validation & Complete Pre-Test Audit</summary>

- **In-Sample vs. Out-of-Sample Clarification ([`docs/OVERFITTING_AND_RESIDUAL_ANALYSIS.md`](docs/OVERFITTING_AND_RESIDUAL_ANALYSIS.md)):** `21.5514` training MAE (`RMSE 32.6102`, `n = 8,710`) in `reports/advanced_experiments/residual_analysis.json` is **strictly in-sample fit** on the trailing `365`-day window ending `2012-11-05 23:00`—distinct from chronological out-of-sample generalization across Fold 1 (`49.9149`), Fold 2 (`56.1364`), and holdout (`41.1099`).
- **Adversarial Validation (`ROC-AUC = 1.0`, [`docs/DATA_QUALITY_AUDIT.md`](docs/DATA_QUALITY_AUDIT.md)):** Classifying pre-test (`n = 16,385`) vs. December holdout (`n = 670`) on forecast-origin features yields 5-fold ROC-AUC `1.0000` purely from calendar indices (`day_of_year = 0.48644`, `yr = 0.00998`, `doy_sin = 0.00013`) isolating consecutive December dates and seasonal cooling (`temp` `0.5041 -> 0.3184`)—confirming **pure temporal regime shift with zero target leakage**.
- **Full Reports:** [`docs/ADVANCED_MODEL_IMPROVEMENTS.md`](docs/ADVANCED_MODEL_IMPROVEMENTS.md) & [`reports/advanced_experiments/advanced_experiments.csv`](reports/advanced_experiments/advanced_experiments.csv).

</details>

---

## Explainability and Uncertainty

- **Model-Faithful Attribution:**
  - `hist_gradient_boosting`: Exact `shap.TreeExplainer` grouped into human-readable drivers (`assert_no_technical_jargon`, zero raw variable names).
  - `seasonal_naive_weekly`: Exact `t - 168h` lookup timestamp, fallback depth, and observed historical count.
  - `classical_mstl_arima`: Explicit `Trend + Daily Seasonal + Weekly Seasonal + ARIMA Residual` additive components.
- **Empirical Uncertainty ([`src/mobility_demand/uncertainty/calibrator.py`](src/mobility_demand/uncertainty/calibrator.py)):** Hour-specific `[q10, q90]` residual quantiles fitted strictly on pre-test validation residuals (`78.51%` in-calibration coverage) yield **`86.42%` out-of-sample 80% coverage** (`mean width = 159.36` rentals/hr).
- **Counterfactual Sensitivity Audit ([`reports/explanation_validation.json`](reports/explanation_validation.json)):** Across `27` checks on `Dec 04`, `Dec 14`, `Dec 25`, and `Dec 31`: **`14 PASS`**, **`8 FAIL`**, **`1 INCONCLUSIVE`** (tree plateau), **`4 INVALID_TEST`** (isolated raw probes) — **`63.6%` (`14/22`) valid conclusive pass rate**, with **`3/3` holiday schedule counterfactuals passing**. Attributions measure statistical regressor sensitivity, never real-world causality. See [`docs/EXPLANATION_VALIDATION.md`](docs/EXPLANATION_VALIDATION.md).

---

## Selected Visual Evidence

### Live Streamlit Application Views

![Forecast Explorer dashboard showing predicted versus observed demand with 80 percent interval](reports/screenshots/01_forecast_explorer.png)
*Forecast Explorer (`app/Home.py`): 24-hour demand profile with 80% uncertainty band, non-clipped 3+3 KPI layout, plain-language explanations, and staging schedule (`1440px` desktop capture).*

![Model Laboratory dashboard comparing untouched 28-day holdout accuracy and CPU runtime](reports/screenshots/02_model_laboratory.png)
*Model Laboratory (`app/pages/01_Model_Laboratory.py`): Untouched 28-day holdout benchmark table and interactive accuracy-vs-runtime charts separated from pre-test tuning.*

![Explanation and Trust Center dashboard showing attribution cards and full-width evidence tables](reports/screenshots/03_explanation_and_trust.png)
*Explanation & Trust Center (`app/pages/02_Explanation_and_Trust.py`): Statistical attribution vs. historical benchmark cards paired with full-width daily and peak-hour driver tables.*

### Reproducible Analytical Evidence ([`scripts/generate_comparison_visuals.py`](scripts/generate_comparison_visuals.py))

![Holdout actual versus predicted forecasts and 80 percent bands for normal and Christmas weeks](reports/figures/05_holdout_forecast_and_intervals.png)
*1. Normal week (`Dec 10–16`) and Christmas week (`Dec 22–28`) actuals vs. `HistGBR (TUNE-C4)` and `Seasonal Naive`, illustrating the 82.1% MAE drop on Christmas Day (`35.34` vs `197.35`).*

![Grouped TreeSHAP drivers and 27-check counterfactual perturbation audit](reports/figures/08_shap_and_perturbation_evidence.png)
*2. Grouped `TreeSHAP` daily attribution contrast (`2012-12-04` workday vs. `2012-12-25` Christmas) paired with the 27-check counterfactual validation audit (`3/3` holiday checks passing).*

<details>
<summary>Additional Holdout Error, Runtime & Residual Diagnostic Figures (`06` & `07`)</summary>

![Untouched 28-day error metrics and daily-refit CPU runtime comparison](reports/figures/06_model_accuracy_and_runtime.png)
*Overall MAE/RMSE, Peak-Hour MAE (`08,17,18`), Holiday MAE (`Dec 25`), and 28-day CPU wall runtime (`199.46s` combined pipeline).*

![Holdout residual distribution, hourly MAE/RMSE curve, and high-demand regime bias](reports/figures/07_residual_and_peak_diagnostics.png)
*Holdout residual histogram (`n = 670`, mean bias `+10.79`), hourly error concentration (`08:00`, `17:00`, `18:00`), and demand-regime bias (`64.1%` underprediction in `>= q75` surge hours).*

</details>

---

## Installation and Execution

Requires Python `3.12` (verified locally on `3.12.16`) and [`uv`](https://docs.astral.sh/uv/).

Install pinned dependencies from `uv.lock`:

```powershell
uv sync --locked --dev
```

Download the UCI Bike Sharing dataset into `data/raw/hour.csv`:

```powershell
uv run python scripts/download_data.py
```

Run schema, chronological, and gap validation:

```powershell
uv run python scripts/validate_data.py
```

Launch the interactive 3-page Streamlit dashboard:

```powershell
uv run streamlit run app/Home.py
```

Run the untouched 28-day rolling evaluation across all three model families:

```powershell
uv run python scripts/run_evaluation.py
```

<details>
<summary>Extended CLI Pipelines (Tuning, Counterfactual Validation, Figure Gallery & Troubleshooting)</summary>

```powershell
uv run python scripts/run_eda.py
```

```powershell
uv run python scripts/run_tuning.py
```

```powershell
uv run python scripts/run_explanation_validation.py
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

**Troubleshooting:** Run `download_data.py` before `run_evaluation.py` or `streamlit run app/Home.py` on a clean checkout so `data/raw/hour.csv` and `artifacts/evaluation/pretest_residual_calibrator.joblib` exist locally.

</details>

---

## Data and Validation

- **Source:** Fanaee-T, Hadi (2013), *UCI Bike Sharing Dataset* (`data/raw/hour.csv`, `17,379` rows spanning `2011-01-01 00:00:00` to `2012-12-31 23:00:00`; SHA-256 `e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f`).
- **Validation ([`reports/data_validation.json`](reports/data_validation.json)):** `0` missing column values, `0` duplicate rows/timestamps, strictly chronological, `0` count mismatches (`casual + registered == cnt`), and `165` documented hourly gaps (`2` during the final 28-day test window on Dec 24 & Dec 25 -> `670` observed / `672` slots). Missing counts are never fabricated.

---

## Testing and Engineering Quality

Execute the automated test suite (`30` unit, leakage, explainability, uncertainty, and Streamlit `AppTest` checks):

```powershell
uv run pytest
```

Verify Ruff linting, formatting, dependency consistency, and repository secret/hygiene checks:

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
<summary>CI Workflow & Audited Submission Checklists</summary>

- **GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):** Least-privilege `permissions: contents: read` workflow running `uv sync --locked --dev`, `ruff check .`, `ruff format --check .`, package import smoke check, and `uv run pytest` on `push` and `pull_request` (`main` merged CI green).
- **Checklists:** Original engineering checklist ([`docs/implementation_checklist.md`](docs/implementation_checklist.md): `138` items) and Phase 4 ML readiness checklist ([`docs/ADDITIONAL_ML_CHECKLIST.md`](docs/ADDITIONAL_ML_CHECKLIST.md): `20` items).

</details>

---

## Project Structure

```text
├── .github/workflows/           # Least-privilege Ruff + Pytest CI workflow (ci.yml)
├── .streamlit/                  # Streamlit light analytical theme configuration
├── app/                         # Streamlit 3-page dashboard (Home.py, pages/, shared components/)
├── artifacts/evaluation/        # Pre-test residual calibrator (.joblib) & 28d test predictions (.parquet)
├── docs/                        # System & UI design guides, history, audit reports, and checklists
├── experiments/results/         # Pre-test chronological tuning CSV/JSON outputs
├── reports/                     # Validation JSONs, comparison tables, gallery figures, and screenshots
├── scripts/                     # CLI entry points for ingestion, tuning, evaluation, plotting, and audits
├── src/mobility_demand/         # Core package (data, features, models, forecasting, explainability, uncertainty, advisor)
└── tests/                       # Automated unit, leakage, explainability, and Streamlit AppTest suites
```

---

## Reproducibility

- Requires Python `>=3.12,<3.13` with exact dependencies locked in [`uv.lock`](uv.lock) and [`pyproject.toml`](pyproject.toml) (`65` packages compatible via `uv pip check`).
- Deterministic execution governed by `MOBILITY_RANDOM_SEED=42` in [`src/mobility_demand/config.py`](src/mobility_demand/config.py) (`HistGBRForecaster` + TreeSHAP background sampling). Verified from scratch in a clean clone (`uv sync --locked --dev`, data download/validation, `ruff`, `pytest`, and `security_audit.py`). See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

---

## Limitations and Non-Goals

- **Offline Workbench Only (Non-Goal):** Designed as a reproducible local forecasting and evaluation suite rather than a live commercial fleet service, cloud API, or real-time telemetry pipeline.
- **Excluded Target Weather:** Omitting target-day UCI weather prevents oracle leakage, but causes unexpected storms (`weathersit=3`) to degrade MAE to `95.30` (`+90.50` bias).
- **Aggregate Granularity & Calendar Edge Cases:** Predicts city-wide total rentals (`cnt`), not station-level dock imbalances or rebalancing truck routes; `2012-12-24` (`workingday=1, holiday=0`) produces the top three hourly errors (`369.32–405.42`), and only `21` holidays appear across two years.
- **Non-Causal Explanations & UCI Schema Limits:** TreeSHAP attributions and empirical `[q10, q90]` intervals do not prove causality or guarantee distribution-free coverage; the 18-column UCI schema lacks demographic/PII fields, precluding demographic fairness audits. See [`docs/limitations.md`](docs/limitations.md).

---

## License

Distributed under the [MIT License](LICENSE). Development history and milestone commits are documented in [`docs/DEVELOPMENT_HISTORY.md`](docs/DEVELOPMENT_HISTORY.md).
