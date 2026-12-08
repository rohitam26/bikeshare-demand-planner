# As-Built System Design & Architecture

This document describes the **actual implemented architecture** of the **Bike-Share Demand Planner with Explainable Forecasts** (**Mobility Demand Modeling System**, `src/mobility_demand/`) as verified across source modules, FastAPI service endpoints, Streamlit entry points, CLI pipelines, persisted artifacts, tests, and GitHub Actions CI. It intentionally excludes unimplemented external telemetry or station-level dispatch systems.

---

## 1. System Overview

The system generates leakage-free, explainable 24-hour-ahead hourly bike-share demand forecasts (`00:00`–`23:00` for day $D$) strictly from information available at `forecast_origin` $t_0(D) = (D - 1)\ 23{:}00{:}00$. It runs locally via Python CLI scripts (`scripts/`), a FastAPI + SQLAlchemy backend (`src/mobility_demand/api/` & `db/`), and a 4-page interactive Streamlit operations console (`app/`) backed by the installable `mobility_demand` package (`src/mobility_demand/`).

---

## 2. Architectural Goals

1. **Strict Temporal Isolation:** Make future-day actuals (`cnt`, `casual`, `registered`) and target-day observed UCI weather (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) structurally unreachable during feature construction and prediction (`LeakageError`).
2. **Modular Model Interchangeability:** Enforce one common interface (`BaseForecaster` / `ForecastOutput`) across baseline (`SeasonalNaiveBaseline`), gradient boosted trees (`HistGBRForecaster`), and classical decomposition (`ClassicalMSTLArimaForecaster`).
3. **Model-Faithful Explainability:** Bind explanations dynamically to whichever model generated the forecast, strictly separating statistical attribution, counterfactual sensitivity probes, and empirical uncertainty intervals.
4. **Offline Reproducibility & Auditability:** Pin dependencies (`uv.lock`), centralize filesystem paths (`ProjectConfig`), persist evaluation outputs cleanly under `reports/`, `experiments/results/`, and `artifacts/evaluation/`, and verify behavior automatically via `pytest` and GitHub Actions CI.

---

## 3. Actual Component Responsibilities

| Component / Directory | Entry Points & Modules | Concrete Responsibility |
|---|---|---|
| **Runtime Config** | `src/mobility_demand/config.py` | Immutable `ProjectConfig` (`DEFAULT_CONFIG`) resolving relative workspace paths and `MOBILITY_*` env overrides (`random_seed=42`, `test_days=28`). |
| **Data Layer** | `src/mobility_demand/data/loader.py`, `validation.py` | Downloads immutable UCI `hour.csv` (`download_uci_bike_sharing`), loads read-only (`load_hourly_data`), validates schema/monotonicity/`165` gaps (`validate_hourly_dataframe`). |
| **Feature & Contract Layer** | `src/mobility_demand/features/contract.py`, `calendar.py`, `builder.py` | Enforces `assert_forecast_origin_integrity`, excludes `FORBIDDEN_TARGET_OBSERVED_COLUMNS`, builds future calendar & gap-safe `>= 24h` lag/rolling matrices (`build_features`, `build_training_dataset`). |
| **Forecasting Models** | `src/mobility_demand/models/base.py`, `baseline.py`, `gradient_boosting.py`, `classical_forecaster.py`, `registry.py` | Implements `BaseForecaster.fit` / `predict_day` / `get_config` and standardized `ForecastOutput` payloads across all 3 model families. |
| **Forecasting Orchestration** | `src/mobility_demand/forecasting/splits.py`, `rolling_origin.py`, `prediction_service.py` | Chronological pre-test/holdout splits (`split_final_test_days`), rolling day-ahead backtest (`run_rolling_day_ahead_evaluation`), and unified single-day package service (`create_forecast_package_for_day`). |
| **Evaluation Metrics** | `src/mobility_demand/evaluation/metrics.py` | Computes `MAE`, `RMSE`, `bias`, and segmented breakdowns (`workingday`, `non_workingday`, `peak_hours_08_17_18`, `holiday`, `daily_total`). |
| **Explainability Engine** | `src/mobility_demand/explainability/` (`feature_attribution.py`, `baseline_explanation.py`, `natural_language.py`, `validation.py`, `schema.py`) | Generates `DailyForecastExplanation` (`TreeSHAP` grouped via `FACTOR_GROUP_MAP`, `t-168h` lookup, `MSTL` additive components), checks `FORBIDDEN_OPERATOR_JARGON`, and runs `validate_histgbr_perturbations`. |
| **Uncertainty & Advisor** | `src/mobility_demand/uncertainty/calibrator.py`, `recommendations/operator_advisor.py` | Calibrates pre-test hourly `[q10, q90]` residual intervals (`ResidualCalibrator`), signals holiday/shift uncertainty (`DayReliabilityAssessment`), and generates aggregate fleet staging windows (`OperationalRecommendation`). |
| **CLI Scripts** | `scripts/*.py` | Standalone pipelines for acquisition, validation, EDA, tuning, 28d evaluation, counterfactual audit, diagnostics, figure generation, and security scanning. |
| **Streamlit & FastAPI App** | `app/Home.py`, `app/pages/01_Operator_Planning.py`, `02_Model_Laboratory.py`, `03_Explanation_and_Trust.py`, `app/components/{api_client,state,charts}.py` | Interactive 4-page operations UI consuming FastAPI endpoints (`api_client.py`, with automatic in-process ASGI fallback) and saved evaluation artifacts. |
| **Tests & CI** | `tests/{unit,leakage,explainability,app}/`, `.github/workflows/ci.yml` | 45+ automated pytest checks (including FastAPI, DB migrations, Streamlit `AppTest`, and leakage invariance) executed locally and on GitHub Actions (`ubuntu-latest`, `contents: read`). |

---

## 4. System Context

The system operates strictly as an offline analytical & forecasting workstation/dashboard with zero external runtime API calls once `data/raw/hour.csv` is downloaded.

```mermaid
flowchart LR
    UCI["UCI Machine Learning Repository<br/>(Immutable Bike Sharing Archive)"] -->|scripts/download_data.py| LocalData["Local Raw Dataset<br/>data/raw/hour.csv"]
    LocalData --> App["Bike-Share Demand Planner with Explainable Forecasts<br/>(CLI Scripts + Streamlit UI)"]
    Ops["Bike-Share Operations Coordinator<br/>/ ML Reviewer"] <-->|"Selects Date & Model,<br/>Inspects Forecasts & Trust"| App
    App -->|"Persists JSON / CSV /<br/>Parquet / Joblib / PNG"| Artifacts["Local Artifact Store<br/>artifacts/ reports/ experiments/"]
```

*Context summary:* `download_data.py` fetches `hour.csv` once from UCI; all modeling, evaluation, uncertainty calibration, and Streamlit serving run locally without live weather feeds, external databases, or cloud endpoints.

---

## 5. High-Level As-Built Architecture

The diagram below distinguishes the **offline training/evaluation pipeline**, the **runtime day-ahead forecast package service**, and the **presentation/reporting layer**:

```mermaid
flowchart TB
    subgraph Ingestion["1. Data Ingestion & Chronological Splitting"]
        RawCSV["data/raw/hour.csv"] --> Loader["data/loader.py<br/>load_hourly_data()"]
        Loader --> Validator["data/validation.py<br/>validate_hourly_dataframe()"]
        Validator --> Splits["forecasting/splits.py<br/>split_final_test_days()"]
    end

    subgraph OfflineEval["2. Offline Tuning, Calibration & 28-Day Holdout Pipeline"]
        Splits -->|"pre_test_df <= 2012-12-03"| Tuning["scripts/run_tuning.py<br/>14 pre-test runs -> TUNE-C4"]
        Splits -->|"pre_val_split 2012-11-06..12-03"| CalFit["ResidualCalibrator.fit_from_validation_predictions()"]
        Splits -->|"test_dates 2012-12-04..12-31"| Rolling["rolling_origin.py<br/>run_rolling_day_ahead_evaluation()"]
        Tuning -->|"tuning_summary.json"| Rolling
        Rolling --> Metrics["evaluation/metrics.py<br/>compute_segmented_evaluation()"]
        CalFit -->|"pretest_residual_calibrator.joblib"| ArtifactStore["artifacts/evaluation/ & reports/"]
        Metrics -->|"model_comparison.csv & evaluation_summary.json"| ArtifactStore
    end

    subgraph RuntimeSvc["3. Runtime Single-Day Forecast Service (prediction_service.py)"]
        OriginGate["contract.py<br/>assert_forecast_origin_integrity()"] --> Builder["features/builder.py<br/>build_features() + calendar.py"]
        Builder --> Models["models/ (BaseForecaster)<br/>HistGBR | SeasonalNaive | MSTL+ARIMA"]
        Models -->|"ForecastOutput (24h)"| Explainer["explainability/<br/>generate_model_explanation()"]
        Models -->|"ForecastOutput (24h)"| CalAssess["calibrator.py<br/>assess_target_day()"]
        Explainer --> Perturb["validation.py<br/>validate_histgbr_perturbations()"]
        CalAssess --> Advisor["operator_advisor.py<br/>generate_operational_recommendations()"]
        Explainer --> Advisor
    end

    subgraph Presentation["4. Streamlit Presentation & Visual Reporting"]
        Home["app/Home.py<br/>(Operations Console + Tabs)"]
        Plan["app/pages/01_Operator_Planning.py"]
        Lab["app/pages/02_Model_Laboratory.py"]
        Trust["app/pages/03_Explanation_and_Trust.py"]
        State["app/components/state.py<br/>api_client.py & charts.py"]
    end

    Splits --> OriginGate
    ArtifactStore --> State
    RuntimeSvc -->|"FastAPI / DayForecastPackage"| State
    State --> Home
    State --> Plan
    State --> Lab
    State --> Trust
```

*Architecture boundary note:* `app/pages/02_Model_Laboratory.py` consumes offline persisted CSV/JSON reports cleanly without triggering live backtests, whereas `app/Home.py`, `01_Operator_Planning.py`, and `03_Explanation_and_Trust.py` call `components/state.py` backed by FastAPI (`prediction_service.create_forecast_package_for_day()`), automatically falling back in-process via ASGI when no external `uvicorn` host is running.

---

## 6. Data Flow & Feature Pipeline

```mermaid
flowchart LR
    RawCSV["data/raw/hour.csv<br/>(17,379 rows, 18 cols)"] --> Loader["data/loader.py<br/>load_hourly_data()"]
    Loader --> Val["data/validation.py<br/>Schema, monotonicity & 165 gaps check"]
    Val --> Split["forecasting/splits.py<br/>Pre-test (<= 2012-12-03) vs 28d Test"]
    Split --> Contract["features/contract.py<br/>assert_forecast_origin_integrity()"]
    Contract --> Calendar["features/calendar.py<br/>build_known_calendar_frame()"]
    Contract --> LagBuilder["features/builder.py<br/>O(N) causal grid & gap fallbacks"]
    Calendar --> FeatureMat["Leakage-Safe Feature Matrix<br/>Calendar + >=24h Lags + Rolling"]
    LagBuilder --> FeatureMat
```

*Data flow summary:* Missing timestamps (`165` across 2011–2012, `2` in Dec 2012) are preserved without synthetic demand fabrication; lag lookups (`lag_24h`, `lag_48h`, `lag_72h`, `lag_168h`, `lag_336h`) resolve via deterministic pre-origin fallbacks inside `features/builder.py`.

---

## 7. Forecast Request Sequence

```mermaid
sequenceDiagram
    actor User as Operations Coordinator
    participant UI as app/Home.py
    participant State as components/state.py
    participant Svc as prediction_service.py
    participant Contract as splits & contract.py
    participant Feat as features/builder.py
    participant Model as Selected BaseForecaster
    participant XAI as explainability/
    participant Cal as ResidualCalibrator
    participant Adv as operator_advisor.py

    User->>UI: Select target_date & model_key
    UI->>State: get_day_forecast_package(target_date, model_key)
    State->>Svc: build_selectable_model(model_key)
    State->>Svc: create_forecast_package_for_day(df, target_date, model, calibrator)
    Svc->>Contract: get_forecast_origin(target_date) -> t0 = (D-1) 23:00:00
    Svc->>Svc: Slice history strictly where timestamp <= t0 (target actuals & weather excluded)
    Svc->>Model: fit(history, origin)
    Note over Model,Feat: build_training_dataset() / MSTL(24,168) / lookup map on <= t0 only
    Svc->>Model: predict_day(history, target_date, origin)
    Model->>Feat: build_features(history, target_date, origin) [calendar + >=24h lags]
    Feat-->>Model: Origin-safe feature matrix (zero target weather / cnt)
    Model-->>Svc: ForecastOutput (24 hourly predictions)
    Svc->>XAI: generate_model_explanation(model, forecast, history, target_date)
    XAI-->>Svc: DailyForecastExplanation (jargon-checked)
    Svc->>Cal: assess_target_day(history, target_date, origin, predictions)
    Cal-->>Svc: DayReliabilityAssessment (80% intervals + holiday/trend alerts)
    Svc->>Adv: generate_operational_recommendations(predictions, explanation, reliability)
    Adv-->>Svc: OperationalRecommendation (network peaks & staging windows)
    opt include_actuals=True (historical test dates only)
        Svc->>Svc: Attach actual_hourly post-prediction (empty dict for future dates)
    end
    Svc-->>State: DayForecastPackage
    State-->>UI: Cached DayForecastPackage -> Render chart, KPIs, explanation & schedule
```

*Sequence boundary note:* During `fit()` and `predict_day()`, target-day actuals (`cnt`) and target-day weather are unreachable. Actual counts (`actual_hourly`) are attached strictly post-prediction for completed holdout dates (`{}` on future dates such as `2013-01-01`).

---

## 8. Model Training and Evaluation Flow

```mermaid
flowchart TD
    PreTest["Pre-Test History<br/>(2011-01-01 .. 2012-12-03)"] --> Screen["Classical 7d Screening<br/>SARIMA vs HARIMAX vs MSTL+ARIMA"]
    PreTest --> Tune["scripts/run_tuning.py<br/>19 runs on 2012-11-06..12-03 -> Select TUNE-R5"]
    PreTest --> AdvAbl["Phase 3 Diagnostics & Ablations<br/>(Fold 1 & Fold 2 -> +150d Recency Weighting TUNE-R5)"]
    PreTest --> Calib["Fit Per-Model ResidualCalibrator on Pre-Test Residuals<br/>(HistGBR 78.51% | Naive 78.66% | MSTL 78.66%)"]

    Holdout["Untouched 28-Day Holdout<br/>(2012-12-04 .. 2012-12-31, 670 obs / 672 slots)"] --> EvalLoop["scripts/run_evaluation.py<br/>Daily Rolling Refit (refit_every_n_days=1)"]
    Tune --> EvalLoop
    EvalLoop --> M1["SeasonalNaiveBaseline (t - 168h)<br/>MAE 62.8776 | RMSE 110.1835 | 1.54s"]
    EvalLoop --> M2["HistGBRForecaster (TUNE-R5)<br/>MAE 39.9218 | RMSE 65.4056 | 93.91s [SELECTED]"]
    EvalLoop --> M3["ClassicalMSTLArimaForecaster<br/>MAE 67.3867 | RMSE 101.3570 | 48.82s"]

    Calib --> CovCheck["evaluate_interval_coverage()<br/>HistGBR 89.85% | Naive 84.93% | MSTL 77.31% Holdout"]
    M2 --> CovCheck
```

*Pipeline isolation:* All hyperparameter search (`run_tuning.py`), classical formulation screening, residual quantile calibration (`ResidualCalibrator`), and Phase 3 ablations (`run_advanced_experiments.py`) consume strictly `pre_test_df` (`<= 2012-12-03`), keeping `2012-12-04..2012-12-31` untouched until final holdout execution (`run_evaluation.py`).

---

## 9. Explanation and Uncertainty Flow

```mermaid
flowchart LR
    Pkg["ForecastOutput (Point Prediction)<br/>What the model predicts for D 00:00..23:00"] --> Dispatch{"Model Type Dispatch<br/>natural_language.py"}

    Dispatch -->|"HistGBRForecaster"| SHAP["feature_attribution.py<br/>shap.TreeExplainer + FACTOR_GROUP_MAP<br/>[Statistical Feature Attribution]"]
    Dispatch -->|"SeasonalNaiveBaseline"| Rule["baseline_explanation.py<br/>Exact t - 168h / Fallback Provenance<br/>[Lookup Rule Attribution]"]
    Dispatch -->|"ClassicalMSTLArimaForecaster"| Decomp["baseline_explanation.py<br/>Trend + Daily + Weekly + ARIMA Residual<br/>[Additive Component Attribution]"]

    SHAP --> Jargon["assert_no_technical_jargon()<br/>DailyForecastExplanation (Non-Causal)"]
    Rule --> Jargon
    Decomp --> Jargon

    Pkg -->|"HistGBR Only"| Perturb["validation.py<br/>validate_histgbr_perturbations()<br/>Rebuilds dependent features via build_features()<br/>Classifies: PASS | FAIL | INCONCLUSIVE | INVALID_TEST<br/>[Counterfactual Sensitivity Audit]"]
    Pkg --> Calib["uncertainty/calibrator.py<br/>ResidualCalibrator.assess_target_day()<br/>Pre-test [q10, q90] quantiles + Unusual-day flags<br/>[Empirical Uncertainty Intervals]"]

    Jargon --> Rec["operator_advisor.py<br/>Aggregate Preparation & Staging Guidance"]
    Calib --> Rec
```

**Distinction of Concerns:**
- **Prediction (`predict_day`):** Conditional hourly point estimate for $h \in [0, 23]$.
- **Feature Attribution (`TreeSHAP` / Lookup / Decomposition):** Explains how internal inputs shifted predictions relative to baseline—**statistical attribution, not causal proof**.
- **Counterfactual Sensitivity (`validate_histgbr_perturbations`):** Tests directional model responsiveness under history-consistent feature rebuilds (`16 PASS, 5 FAIL, 2 INCONCLUSIVE, 4 INVALID_TEST` across `27` representative checks; `86.7%` concept-group directional sign match across all `28` days).
- **Empirical Uncertainty (`ResidualCalibrator`):** Expresses historical residual dispersion per model family (`HistGBR 89.85%`, `SeasonalNaive 84.93%`, `MSTL+ARIMA 77.31%` empirical holdout coverage), not distribution-free guarantees.

---

## 10. Application Architecture

```mermaid
flowchart TB
    subgraph Pages["Streamlit UI Pages (app/)"]
        P1["app/Home.py<br/>Operator Console (Planner, What-If, Lab Tabs)"]
        P2["app/pages/01_Operator_Planning.py<br/>Peak Staging & Scenarios"]
        P3["app/pages/02_Model_Laboratory.py<br/>Benchmarks, Tuning & Weather Audit"]
        P4["app/pages/03_Explanation_and_Trust.py<br/>Attribution, Perturbation & Feature Contract"]
    end

    subgraph SharedUI["Shared Dashboard Layer (app/components/)"]
        State["state.py (@st.cache_data / @st.cache_resource)"]
        Charts["charts.py (Plotly interactive figures)"]
    end

    subgraph CorePkg["Installable Package (src/mobility_demand/)"]
        Data["data/"]
        Feat["features/"]
        Mod["models/"]
        Fcst["forecasting/"]
        XAI["explainability/"]
        Unc["uncertainty/"]
        Adv["recommendations/"]
        Cfg["config.py"]
    end

    subgraph Disk["Repository Assets & Outputs"]
        RawDir["data/raw/hour.csv & sample/"]
        ArtDir["artifacts/evaluation/ (.joblib, .parquet)"]
        ExpDir["experiments/results/ (tuning CSV/JSON)"]
        RepDir["reports/ (JSONs, CSV, figures, screenshots)"]
    end

    P1 --> State
    P1 --> Charts
    P2 --> State
    P3 --> State
    P3 --> Charts
    P4 --> State
    P4 --> Charts
    P4 --> CorePkg

    State --> Fcst
    State --> Data
    State --> Unc
    State --> Disk
    CorePkg --> Cfg
```

**Repository Directory & Developer Execution Flow:**
- `app/`: Streamlit entry point (`Home.py`), `01_Operator_Planning.py`, `02_Model_Laboratory.py`, `03_Explanation_and_Trust.py`, and shared `components/` (`api_client.py`, `state.py`, `charts.py`, `theme.py`).
- `src/mobility_demand/`: Core domain package (`api`, `db`, `data`, `features`, `models`, `forecasting`, `evaluation`, `explainability`, `uncertainty`, `recommendations`, `config.py`).
- `scripts/`, `tests/`, `docs/`, `.github/workflows/`: CLI execution entry points, 45+ automated tests, engineering documentation, and `ci.yml` (`ruff`, security audit, `pytest`).

```mermaid
flowchart LR
    Clone["git clone / checkout"] --> Env["uv sync --locked --dev<br/>(Python 3.12)"]
    Env --> Down["uv run python scripts/download_data.py<br/>-> data/raw/hour.csv"]
    Down --> Val["uv run python scripts/validate_data.py<br/>-> reports/data_validation.json"]
    Val --> Eval["uv run python scripts/run_evaluation.py<br/>-> artifacts/evaluation/ & reports/"]
    Val --> QA["Local Quality Gates<br/>ruff check . | ruff format --check .<br/>pytest (45+) | security_audit.py"]
    Eval --> UI["uv run streamlit run app/Home.py"]
    QA --> Push["git push origin main"]
    Push --> CI["GitHub Actions (.github/workflows/ci.yml)<br/>push & pull_request verification"]
```

---

## 11. Data Storage and Artifact Management

- **Raw & Processed Data (`data/`):** `data/raw/hour.csv` (`1.10 MB`, gitignored) + `data/processed/hour_validated.parquet` (gitignored) + tracked `data/sample/hour_sample.csv` (`336` rows).
- **Evaluation Artifacts (`artifacts/evaluation/`):** `pretest_residual_calibrator.joblib` (`1.0 KB`, loaded via `components.state.load_calibrator()`) and `test_predictions_28d.parquet` (`35.4 KB`).
- **Tuning & Reporting Stores (`experiments/results/`, `reports/`):** Pre-test tuning logs (`tuning_experiments.csv`, `tuning_summary.json`), untouched evaluation summaries (`model_comparison.csv`, `evaluation_summary.json`), counterfactual validation (`explanation_validation.json`), Phase 3 ablations (`reports/advanced_experiments/`), and reproducible figures (`reports/figures/01..08*.png`).

---

## 12. Security and Leakage-Prevention Boundaries

- **Forecast-Time Boundaries (`src/mobility_demand/features/contract.py`):** Rejects post-origin history (`max(history) > origin`), target timestamps `<= origin`, sub-24h lags, and target-day weather/demand columns (`FORBIDDEN_TARGET_OBSERVED_COLUMNS`) via `LeakageError`.
- **UI Jargon Safety (`explainability/natural_language.py`):** Checks rendered text against `FORBIDDEN_OPERATOR_JARGON`.
- **Privacy:** `data/raw/hour.csv` stores aggregate city-wide hourly counts only (`0` PII or demographic attributes).
- **Repository & CI Security:** `.gitignore` blocks `.env` and raw binaries; `.github/workflows/ci.yml` runs with `permissions: contents: read`; `scripts/security_audit.py` audits all tracked files and commit diffs for secrets.

---

## 13. Reproducibility

- **Determinism:** `ProjectConfig.random_seed = 42` propagates to `HistGBRForecaster` and TreeSHAP background sampling; `uv.lock` guarantees identical dependency versions across clean checkouts (verified via isolated temp-clone tests).
- **Artifact Recovery:** `app/Home.py`, `01_Operator_Planning.py`, and `03_Explanation_and_Trust.py` check `data/raw/hour.csv` and `pretest_residual_calibrator.joblib` at startup and instruct users to run `scripts/download_data.py` and `scripts/run_evaluation.py` when missing.

---

## 14. Failure Handling and Limitations

- **Unobserved Timestamp Gaps:** `165` historical gaps in `hour.csv` (`2` during the 28-day holdout) are never synthetically imputed; lag builders resolve via pre-origin fallbacks and metric computation evaluates strictly on observed ground truth.
- **Structural Boundaries:** Severe unmodeled storms (`weathersit=3`: MAE `95.30`), unflagged holiday eves (`2012-12-24` labeled `workingday=1, holiday=0`), sparse holiday rows (`21` days), and aggregate city-wide granularity are documented in [`limitations.md`](limitations.md).

---

## 15. Non-Goals and Future Architecture Considerations

- **Explicit Non-Goals:** Live station-level dock balancing, vehicle routing optimization, multi-region fleet microservices, Kubernetes orchestration, GPU training pipelines, and automated README update bots.
- **Future Enhancements:**
  1. Ingest genuine *forecasted* 24h numerical weather feeds under a dedicated `KNOWN_AT_ORIGIN_FORECAST` contract version.
  2. Add a known-ahead `is_holiday_eve` calendar feature for future releases without retro-tuning on December 2012.
  3. Support station-level rebalancing targets once dock-level telemetry is available.
