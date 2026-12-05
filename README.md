# Mobility Demand Modeling System

**Explainable Time-Series Forecasting for Bike-Share Operations**

A reproducible, leakage-free 24-hour-ahead bike-share demand forecasting and operational planning system built for the Rapid Acceleration Partners (RAP) ML Engineering Internship Assessment.

---

## 1. Business Problem & Solution Overview

City bike-share operations teams must decide each evening how to stage fleet readiness and redistribution shifts before tomorrow's morning (`08:00`) and evening (`17:00–18:00`) commute peaks. Because operations staff are not data scientists, forecasts must be **accurate, honest about uncertainty on unusual days, and backed by plain-language explanations faithful to the selected model**.

The **Mobility Demand Modeling System** delivers:
- **Leakage-free 24-hour-ahead rolling forecasts** generated from a single daily forecast origin (`(D - 1) 23:00:00`).
- **Rigorous three-approach comparison** across a Seasonal Naive baseline (`t - 168h`), a tuned `HistGradientBoostingRegressor`, and a classical multi-seasonal `MSTL(24, 168) + ARIMA(2, 0, 1)` benchmark.
- **Model-faithful explainability**: grouped `TreeSHAP` attributions for the ML model, exact lookup provenance for the baseline, and additive decomposition for the classical benchmark—rendered in plain language with zero raw technical variable names.
- **Honest uncertainty & counterfactual validation**: pre-test residual prediction intervals, forecast-time-only holiday/unusual-day warnings, and automated perturbation checks.
- **Interactive Streamlit Operations Dashboard** with dynamic model switching, model comparison, live explanation validation, and methodology views.

---

## 2. System Architecture

```mermaid
flowchart LR
    Raw["UCI Dataset<br/>data/raw/hour.csv"] --> Val["Validation & Ingestion<br/>data/loader.py & validation.py"]
    Val --> Split["Chronological Split<br/>Pre-test vs Final 28-Day Holdout"]
    Split --> Origin["Forecast Origin Contract<br/>t0 = (D - 1) 23:00:00"]
    Origin --> Feat["Leakage-Safe Feature Builder<br/>features/builder.py"]
    Feat --> Models["Forecasting Models<br/>SeasonalNaive | HistGBR | MSTL+ARIMA"]
    Models --> Eval["Rolling 24h Evaluator<br/>MAE, RMSE, Segmented & Runtime"]
    Models --> Exp["Explainability Engine<br/>TreeSHAP / Rule / Decomposition"]
    Split --> Unc["Uncertainty Calibrator<br/>Pre-test Residuals + Holiday Flags"]
    Exp --> ValExp["Perturbation Validator<br/>Direction & Magnitude Checks"]
    Models --> Rec["Operator Advisor<br/>Aggregate Network Windows"]
    Eval --> UI["Streamlit Dashboard<br/>app/Home.py & pages/"]
    Exp --> UI
    Unc --> UI
    ValExp --> UI
    Rec --> UI
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for detailed module boundaries.

---

## 3. Dataset Source, Attribution & Validation

- **Source:** Fanaee-T, Hadi (2013), *Bike Sharing Dataset*, UCI Machine Learning Repository: `https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset`
- **Hourly File (`data/raw/hour.csv`):** `17,379` rows spanning `2011-01-01 00:00:00` to `2012-12-31 23:00:00`.
- **Data Quality Findings (`reports/data_validation.json`):**
  - `0` missing column values, `0` duplicate rows, `0` duplicate timestamps, strictly chronological.
  - `165` missing hourly grid timestamps (including `2` hours inside the final 28-day test window on `2012-12-24` and `2012-12-25` -> `670` observed test hours across `672` hourly slots). Missing rental counts are **never fabricated**.
  - Strong daily (`lag_24h` $r = 0.8192$) and weekly (`lag_168h` $r = 0.8762$) autocorrelation, sharp working-day commute peaks (`08:00`, `17:00`, `18:00`), midday weekend peaks (`12:00–14:00`), and `+63%` ridership growth from 2011 (`143.8/hr`) to 2012 (`234.7/hr`).

---

## 4. Leakage Prevention & Weather Policy

- **Single Forecast Origin:** For target day $D$, all 24 hourly predictions (`00:00`–`23:00`) are computed jointly from $t_0(D) = (D - 1)\ 23{:}00{:}00$. Actual demand from earlier hours of day $D$ never enters later hours of day $D$. All demand lags are $\ge 24$ hours (`lag_24h`, `lag_168h`, `lag_336h`).
- **Explicit Weather Exclusion:** The UCI dataset contains *observed* weather (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`), not archived 24-hour-ahead weather forecasts. Observed target-day weather is **structurally excluded** (`FORBIDDEN_TARGET_OBSERVED_COLUMNS`) to prevent oracle leakage.
- **Adversarial Verification:** `tests/leakage/test_leakage_prevention.py` programmatically proves rejection of post-origin history rows, `< 24h` lags, target-day timestamps `<= origin`, and target weather mutations. See [`docs/leakage_prevention.md`](docs/leakage_prevention.md).

---

## 5. Chronological Tuning & 28-Day Evaluation Results

### Pre-Test Tuning (`2012-11-06` to `2012-12-03`, 14 runs in `experiments/results/tuning_experiments.csv`)
- **History Length:** `365 days` (`MAE = 58.81`) outperformed Expanding (`59.37`), `180d` (`61.21`), `90d` (`63.19`), and `28d` (`65.50`), capturing a full annual cycle while discarding stale 2011 growth drift.
- **Lag & Rolling Features:** `lags=[24, 168, 336]` + origin-safe rolling statistics (`MAE = 56.28`) outperformed `[24, 168]` (`59.71`), `[24, 48, 168]` (`60.38`), and `[24, 48, 72, 168, 336]` (`58.81`).
- **Tree Complexity:** `TUNE-C4` (`max_leaf_nodes=31`, `learning_rate=0.10`, `max_iter=150`, `min_samples_leaf=20`, `l2_regularization=0.5`) achieved the best validation score (`MAE = 56.14`, `RMSE = 89.85`).

### Untouched 28-Day Holdout Comparison (`2012-12-04` to `2012-12-31`, Daily Rolling Refit)

| Model | Type | Overall MAE | Overall RMSE | Holiday MAE (`2012-12-25`) | Total Wall Runtime (s) | Selected |
|---|---|---:|---:|---:|---:|:---:|
| **`hist_gradient_boosting`** | Feature-Based ML | **41.11** | **68.28** | **35.34** | 94.81 | **Yes** |
| `seasonal_naive_weekly` | Baseline (`t - 168h`) | 62.88 | 110.18 | 197.35 | 2.00 | No |
| `classical_mstl_arima` | Classical (`MSTL(24,168)+ARIMA`) | 67.39 | 101.36 | 188.67 | 65.65 | No |

- **Total End-to-End Evaluation Runtime:** **`199.46s` (`3.32` minutes)** on CPU (`Python 3.12.16`, Intel64) — well under the `< 10 minutes` (`600s`) budget.
- **Holiday Gain:** Tuned `HistGBR` cuts Christmas Day (`2012-12-25`) hourly MAE by **82.1%** (`35.34` vs `197.35` baseline) by modeling known-ahead `holiday` and `workingday` indicators.
- See [`docs/EVALUATION.md`](docs/EVALUATION.md) and [`experiments/EXPERIMENT_LOG.md`](experiments/EXPERIMENT_LOG.md) for full segmented analysis.

### Advanced Data-Centric ML Experiments & Production Readiness Audit
- Evaluated `8` pre-test controlled hypotheses across Fold 1 (`2012-10-09..2012-11-05`) and Fold 2 (`2012-11-06..2012-12-03`) covering explicit calendar interactions, origin-lagged weather (`EXP-33-HISTWX`), Stage-2 Ridge residual correction, `2x` peak weighting, `q=0.60` quantile loss, and equal/simplex-optimized multi-model blends (`reports/advanced_experiments/`).
- **Outcome:** Retained `HistGBR (TUNE-C4)` unchanged as the production model; rejected blends (`Fold 2 MAE 57.65–63.61`), residual correction (`56.86`), and peak weighting/quantile loss (`56.55–59.39`), and declined promoting `EXP-33-HISTWX` (`MAE 55.12`) because Fold 2 RMSE (`89.97` vs `89.85`) and Peak MAE (`114.77` vs `114.86`) did not justify `+70%` runtime or weather-sensor coupling. See [`docs/ADVANCED_MODEL_IMPROVEMENTS.md`](docs/ADVANCED_MODEL_IMPROVEMENTS.md).
- **ML Engineering Audit:** Added data quality/outlier verification ([`docs/DATA_QUALITY_AUDIT.md`](docs/DATA_QUALITY_AUDIT.md)), overfitting & segmented residual diagnostics ([`docs/OVERFITTING_AND_RESIDUAL_ANALYSIS.md`](docs/OVERFITTING_AND_RESIDUAL_ANALYSIS.md)), reproducibility spec ([`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)), drift monitoring ([`docs/DRIFT_MONITORING.md`](docs/DRIFT_MONITORING.md)), operational/privacy readiness ([`docs/OPERATIONAL_READINESS.md`](docs/OPERATIONAL_READINESS.md)), and the 20-item readiness checklist ([`docs/ADDITIONAL_ML_CHECKLIST.md`](docs/ADDITIONAL_ML_CHECKLIST.md)).

---

## 6. Explainability, Uncertainty & Perturbation Validation

- **Model-Faithful Switching:** Changing the dashboard's model selector dynamically updates forecasts, metrics, recommendations, and explanations (`TreeSHAP` for `HistGBR`, exact `t-168h` lookup for Baseline, additive components for `MSTL+ARIMA`).
- **Uncertainty Calibration:** Pre-test chronological residuals (`2012-11-06` to `2012-12-03`) yield `78.51%` in-calibration 80% interval coverage and **`86.42%` out-of-sample 80% coverage** (`mean width = 159.36` rentals/hr across `670` test hours); unusual-day alerts (e.g., Christmas Day) rely strictly on forecast-time calendar/historical signals and do not represent coverage guarantees.
- **Perturbation Validation (`reports/explanation_validation.json`):** History-consistent perturbations rebuild dependent lags and rolling statistics via `build_features` and classify checks into `PASS`, `FAIL`, `INCONCLUSIVE`, and `INVALID_TEST`:
  - Across `27` checks on `2012-12-04`, `2012-12-14`, `2012-12-25`, and `2012-12-31`: **`14 PASS`**, **`8 FAIL`**, **`1 INCONCLUSIVE`** (tree plateau on Christmas `lag_24h` drop), **`4 INVALID_TEST`** (diagnostic isolated raw column probes) — **`63.6%` (`14/22`) valid conclusive pass rate** (calendar holiday counterfactuals passed `3/3`, `100%`). See [`docs/explanation_method_writeup.md`](docs/explanation_method_writeup.md) and [`docs/EXPLANATION_VALIDATION.md`](docs/EXPLANATION_VALIDATION.md).

---

## 7. Quickstart & Reproduction

### Prerequisites
- Python `3.12` (`3.12.16` verified)
- [`uv`](https://docs.astral.sh/uv/)

### Installation & Environment Setup
```powershell
uv sync --dev
Copy-Item .env.example .env  # optional; defaults work out of the box
```

### Reproducible Pipeline Execution
```powershell
# 1. Acquire immutable UCI dataset into data/raw/
uv run python scripts/download_data.py

# 2. Validate schema, duplicates, and timestamp gaps
uv run python scripts/validate_data.py

# 3. Generate exploratory figures and stats (reports/figures/)
uv run python scripts/run_eda.py

# 4. Run chronological pre-test tuning (experiments/results/)
uv run python scripts/run_tuning.py

# 5. Run untouched 28-day rolling evaluation & perturbation validation
uv run python scripts/run_evaluation.py
uv run python scripts/run_explanation_validation.py
```

### Launch Interactive Streamlit Dashboard
```powershell
uv run streamlit run app/Home.py
```

### Run Tests, Lint & Security Audit
```powershell
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv run python scripts/security_audit.py
```

---

## 8. Repository Structure

```text
├── app/                         # Streamlit dashboard (Home.py, 01_Model_Laboratory.py, 02_Explanation_and_Trust.py, components/)
├── artifacts/evaluation/        # Pre-test residual calibrator & 28-day test predictions (gitignored)
├── data/                        # raw/ (gitignored), processed/ (gitignored), sample/
├── docs/                        # Audit, architecture, data/leakage, model selection, checklist, write-up, demo script
├── experiments/results/         # Pre-test tuning logs & summary JSON
├── reports/figures/             # EDA plots, model_comparison.csv, evaluation_summary.json
├── scripts/                     # CLI entry points for data, EDA, tuning, evaluation, validation, security audit
├── src/mobility_demand/         # Core package (data, features, models, forecasting, evaluation, explainability, uncertainty, recommendations)
├── tests/                       # unit/, leakage/, explainability/, app/ tests
├── .github/workflows/ci.yml     # Automated Ruff + Pytest CI (least-privilege contents: read)
├── LICENSE                      # MIT License
├── pyproject.toml
└── uv.lock
```

---

## 9. Dashboard Screenshots & Demo

### Live Application Screenshots
- **Forecast Explorer:** [`reports/screenshots/01_forecast_explorer.png`](reports/screenshots/01_forecast_explorer.png)
- **Model Laboratory:** [`reports/screenshots/02_model_laboratory.png`](reports/screenshots/02_model_laboratory.png)
- **Explanation & Trust Center:** [`reports/screenshots/03_explanation_and_trust.png`](reports/screenshots/03_explanation_and_trust.png)

![Forecast Explorer](reports/screenshots/01_forecast_explorer.png)
![Model Laboratory](reports/screenshots/02_model_laboratory.png)
![Explanation and Trust Center](reports/screenshots/03_explanation_and_trust.png)

## 10. Limitations & Demo Script

- **Limitations:** Detailed in [`docs/limitations.md`](docs/limitations.md) — excludes target-day observed weather, predicts aggregate network demand (not station-level dock inventory), has sparse public holiday samples (`21` days across 2 years), and explanations reflect model attribution rather than causal proof.
- **Demo Script:** [`docs/demo_script.md`](docs/demo_script.md)
- **Demo Video Link:** _[Pending user recording — follow `docs/demo_script.md` for the 3–5 minute walkthrough]_
