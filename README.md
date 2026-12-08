<div align="center">

<p align="center">
  <img src="docs/assets/project_banner.svg" alt="Bike-Share Demand Planner with Explainable Forecasts Banner" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Streamlit-4--Page_App-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/scikit--learn-HistGradientBoosting-F7931E?logo=scikit-learn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Explainability-SHAP_%2B_Audit-6A1B9A" alt="Explainability" />
  <img src="https://img.shields.io/badge/License-Repository_Included-blue" alt="License" />
</p>

<p align="center">
  <strong>Deliverables at a Glance:</strong>
  <a href="writeup.pdf">1-Page Explanation Write-Up (PDF)</a> &bull;
  <a href="docs/EXPLANATION_METHOD_WRITEUP.md">Explanation Method &amp; Validation (Markdown)</a> &bull;
  <a href="app/Home.py">Operations Console (<code>app/Home.py</code>)</a> &bull;
  <a href="app/pages/01_Operator_Planning.py">Operator Planning</a> &bull;
  <a href="app/pages/02_Model_Laboratory.py">Model Laboratory</a> &bull;
  <a href="app/pages/03_Explanation_and_Trust.py">Explanation &amp; Trust</a> &bull;
  <a href="#demo-video">Demo Video Walkthrough (4:15)</a>
</p>

</div>

# Bike-Share Demand Planner with Explainable Forecasts

An explainable 24-hour-ahead bike-share demand forecasting and operational planning system, implemented as the **Mobility Demand Modeling System**.

I designed the forecasting, uncertainty calibration, and persistence pipeline around a strict `(D-1) 23:00` forecast origin, empirically calibrated 80% uncertainty bounds, model-faithful TreeSHAP and time-series decomposition explanations verified against live counterfactual perturbations, a FastAPI + SQLAlchemy backend, and a card-based Streamlit operator console.

---

## Requirements Traceability Matrix

| Assignment Requirement | Implementation & Module Path | Verified Quantitative Evidence |
| :--- | :--- | :--- |
| **Req 1: Compare Baseline, ML & Classical** | [src/mobility_demand/models/](src/mobility_demand/models/gradient_boosting.py) • [scripts/run_evaluation.py](scripts/run_evaluation.py) | `HistGBR`: `39.92 MAE / 65.41 RMSE` vs. `SeasonalNaive` (`62.88`) & `MSTL+ARIMA` (`67.39`) |
| **Req 2: Rolling 24h on Final 28 Days** | [src/mobility_demand/forecasting/rolling_origin.py](src/mobility_demand/forecasting/rolling_origin.py) | `2012-12-04` to `2012-12-31` (`28` daily refits, `670` observed / `672` hourly slots) |
| **Req 3: Zero Target-Day Leakage (`<= 23:00`)** | [src/mobility_demand/features/contract.py](src/mobility_demand/features/contract.py) • [tests/leakage/](tests/leakage/test_leakage_prevention.py) | `FORBIDDEN_TARGET_OBSERVED_COLUMNS` enforced (`HTTP 422`); lags strict `>= 24h` |
| **Req 4: Tune 3+ Settings Pre-Test & Select** | [scripts/run_tuning.py](scripts/run_tuning.py) • [experiments/results/tuning_summary.json](experiments/results/tuning_summary.json) | `19` pre-test runs (`<= 2012-12-03`): window (`365d`), lags (`24,168,336`), tree & `150d` recency (`TUNE-R5`) |
| **Req 5: Forecast-Time Weather Realism Audit** | [scripts/run_weather_ablation.py](scripts/run_weather_ablation.py) • [reports/weather_ablation.csv](reports/weather_ablation.csv) | Legitimate `A` (`39.92`) & `B1` (`40.86`) vs. non-operational `B2` (`35.71`) & `C` (`35.03`) |
| **Req 6: Day & Peak Explanations + Audit** | [src/mobility_demand/explainability/](src/mobility_demand/explainability/natural_language.py) • [validation.py](src/mobility_demand/explainability/validation.py) | `86.7%` concept sign match, `r=0.9135`, additivity `1.82e-12`, `0` jargon leaks |
| **CPU Budget (`< 10 min`)** | [scripts/run_evaluation.py](scripts/run_evaluation.py) • [02_Model_Laboratory.py](app/pages/02_Model_Laboratory.py) | Full 3-model pipeline (incl. pre-test calibration) completes in **`234.97s`** (`HistGBR` `93.91s`) |
| **1-Page Explanation Write-Up** | [writeup.pdf](writeup.pdf) • [docs/EXPLANATION_METHOD_WRITEUP.md](docs/EXPLANATION_METHOD_WRITEUP.md) | Crisp 1-page PDF + Markdown brief (`610` words) generated cleanly via Matplotlib |
| **4:15 Demo Video (6 Beats)** | [demo/demo_script.md](demo/demo_script.md) • [docs/demo_script.md](docs/demo_script.md) | Word-for-word live Streamlit walkthrough (`12-14`, Baseline, `12-25/26`, What-If, Lab, Leakage) |

---

## Executive Summary & Model Comparison

Over the untouched 28-day December holdout (`2012-12-04` to `2012-12-31`), **`hist_gradient_boosting` (`TUNE-R5`)** outperformed both baselines while executing well inside the 10-minute CPU ceiling (`234.97s` across pre-test calibration and 28-day holdout evaluation for all three model families):

| Model | Selected | Test MAE | Test RMSE | Bias | Total CPU Runtime (s) | Operational Advantage |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`hist_gradient_boosting` (`TUNE-R5`)** | Yes | **`39.92`** | **`65.41`** | `+7.08` | `93.91` (`2.19s` infer) | `-88.4%` Christmas MAE (`22.86` vs `197.35`), millisecond TreeSHAP |
| `seasonal_naive_weekly` (`t-168h`) | No | `62.88` | `110.18` | `+35.46` | `1.54` | Instant lookup rule; misses holidays & demand shifts |
| `classical_mstl_arima` (`MSTL+ARIMA`) | No | `67.39` | `101.36` | `+40.02` | `48.82` | Explicit trend/`s24`/`s168` components; lacks holiday indicators |

**Physical Fleet & Calibration Impact:** Using empirical residual calibration learned strictly on `670` pre-test validation rows per model family (`89.85%` out-of-sample 80% coverage across holdout for `HistGBR`, `160.19` mean interval width vs. `84.93%` / `236.77` Seasonal Naive and `77.31%` / `191.13` MSTL+ARIMA), staging peak commute windows (`08:00, 17:00, 18:00`) toward the calibrated `q90` tail buffer cuts unmet peak rentals by **`91.8%`** (`1,781.0` under Seasonal Naive down to `146.8`), while avoiding **`4,388.6` unnecessary bike-hours** on Christmas Day (`2012-12-25`).

---

## System Architecture and Data Flow

```mermaid
flowchart TD
    A["Raw Hourly Dataset (data/raw/hour.csv)"] --> B["Data Validation & Gap Checks"]
    B --> C["Leakage-Safe Feature Engineering (Origin D-1 23:00)"]
    C --> D["Rolling 28-Day Forecast & Pre-Test Tuning Pipeline"]
    D --> E["Pre-Test Residual Interval Calibration (q10 / q90)"]
    D --> F["TreeSHAP, Decomposition & 28d Perturbation Audit"]
    D --> G["Frozen Parquet, CSV & JSON Artifacts"]
    E --> G
    F --> G
    G --> H["SQLAlchemy Repository (PostgreSQL / SQLite Fallback)"]
    I["Supabase SQL Schema Migrations"] --> H
    H --> J["FastAPI Service (Forecasts, Models, Live What-If, Scenarios)"]
    J --> K["Operator Advisor (VerifyMe, Peak Buffers, CSV Export)"]
    J --> L["Streamlit 4-Page App (Explorer, Planning, Lab, Trust)"]
    K --> L
```

---

## Interactive Dashboard Views

| Operations Console & Tabs (`app/Home.py`) | Model Laboratory (`02_Model_Laboratory.py`) |
| :---: | :---: |
| ![Operations Console](reports/screenshots/01_forecast_explorer.png)<br/>*Normal workday (`2012-12-14`), quick presets, qualitative reliability & VerifyMe readiness, 3 interactive tabs, and 24h interval curve.* | ![Model Laboratory](reports/screenshots/02_model_laboratory.png)<br/>*28-day holdout comparison (`HistGBR` `39.92 MAE`), runtime trade-off (`93.91s` / `234.97s`), tuning, and 4-regime weather audit.* |
| **Explanation & Trust (`03_Explanation_and_Trust.py`)** | **Operator Planning (`01_Operator_Planning.py`)** |
| ![Explanation and Trust](reports/screenshots/03_explanation_and_trust.png)<br/>*28-day trust KPIs (`86.7%` sign match, `r=0.9135`, `0` leaks), 27-check audit & live FastAPI What-If tool.* | ![Operator Planning](reports/screenshots/04_operator_planning.png)<br/>*Peak staging windows, calibrated `[q10, q90]` upper buffers, and persistent hypothetical stress scenarios.* |

1. **[Operations Console (`app/Home.py`)](app/Home.py):** Card-based console with 3 top-level tabs (`Daily Demand Planner`, `Verify Explanations (What-If Check)`, and `Model Comparison & Tuning`), sidebar demo presets (`Dec 14`, `Dec 25`, `Dec 26`), reactive **28-Day Test Error Summary** & per-day/per-model 80% interval coverage, qualitative reliability & VerifyMe readiness, 24h interval chart, Top-3 Peak Hours & Rebalancing Schedule CSV export, and Day + Peak explanations.
2. **[Operator Planning](app/pages/01_Operator_Planning.py):** Peak staging windows, asymmetric upper buffer planning, and hypothetical shortage/surplus scenarios persisted via FastAPI (`POST /scenarios`, `GET /scenarios`).
3. **[Model Laboratory](app/pages/02_Model_Laboratory.py):** Holdout benchmarks, segmented accuracy, 19 pre-test tuning runs, 4-Regime Weather Realism Ablation table (`A`, `B1`, `B2`, `C`), Physical Fleet Operational Impact metrics, `EXP-33-HISTWX`, and live `/models` registry.
4. **[Explanation & Trust Center](app/pages/03_Explanation_and_Trust.py):** 28-day trust KPIs, persisted 27-check audit, `<100ms` warm live **What-If Counterfactual Tool** (Ridership Momentum slider + Holiday/Workday override + 24h overlay chart + Baseline `+0 bikes` proof), and `FEATURE_AVAILABILITY_CATALOG` leakage audit.

---

## Forecasting Evidence Gallery

| 28-Day Holdout Forecast & 80% Intervals | Model Accuracy vs. CPU Runtime |
| :---: | :---: |
| ![Holdout Forecast and Intervals](reports/figures/05_holdout_forecast_and_intervals.png)<br/>*Daily refit `HistGBR` predictions vs. actuals and 80% pre-test calibrated intervals across Dec 4–31 (`89.85%` coverage).* | ![Model Accuracy and Runtime](reports/figures/06_model_accuracy_and_runtime.png)<br/>*Accuracy and CPU runtime trade-off across `HistGBR` (`39.92`), `SeasonalNaive` (`62.88`), and `MSTL+ARIMA` (`67.39`).* |
| **Residual & Peak Hour Diagnostics** | **TreeSHAP Drivers & Counterfactual Audit** |
| ![Residual and Peak Diagnostics](reports/figures/07_residual_and_peak_diagnostics.png)<br/>*Hourly error behavior, commute-peak accuracy, and unmodeled severe-weather/holiday-eve residual boundaries.* | ![SHAP and Perturbation Evidence](reports/figures/08_shap_and_perturbation_evidence.png)<br/>*Grouped TreeSHAP drivers (normal workday vs. Christmas) alongside the 27-check counterfactual audit breakdown.* |

---

## Explainability & Counterfactual Trust Verification

To avoid black-box storytelling, my explanation pipeline dispatches natively per model family (`TreeSHAP` for `HistGBR`, exact `t-168h` lookup rules for `SeasonalNaive`, and additive trend/daily/weekly decomposition for `MSTL+ARIMA`), translates all features through `FACTOR_GROUP_MAP`, and enforces `assert_no_technical_jargon` so zero internal column identifiers leak to operators.

Audited across all **28 holdout days (`2012-12-04` to `2012-12-31`)** in [reports/explanation_validation.json](reports/explanation_validation.json):
- **Concept-Group Directional Sign Match:** **`86.7%`** (`65 / 75` conclusive coherent ridership momentum & calendar counterfactuals; `100%` on downturns & commute holiday toggles).
- **Magnitude Correlation (`Pearson r`):** **`0.9135`** between concept-group TreeSHAP delta and live counterfactual prediction delta.
- **Exact Additivity & Zero Jargon Leaks:** **`1.819e-12`** max reconciliation error (`<= 1e-10`) and **`0` raw variable leaks** across `112` generated narratives.
- **Baseline `+0 Bikes` Invariance Proof:** Toggling tomorrow's holiday schedule in `03_Explanation_and_Trust.py` (`POST /forecasts/{id}/perturbations`) moves `HistGBR` decisively while producing an exact **`+0 bikes` change** on `Seasonal Naive`.

<details>
<summary>What I Tried, What Failed, and What I Kept (Pre-Test Tuning, Weather Realism & 27-Check Audit)</summary>

### 1. Four-Regime Weather Realism Ablation (`reports/weather_ablation.csv`)
| Tier | Regime Name | Governance & Origin Validity | 28d MAE | 28d RMSE | Peak MAE | Storm MAE (`ws>=3`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Regime A** | Strict `(D-1) 23:00:00` Zero-Sensor Lock (`TUNE-R5`) | `100%` Legitimate `<= origin` (Production Default) | `39.92` | `65.41` | `79.88` | `86.37` |
| **Regime B1** | Strictly Causal Pre-Origin Weather Persistence (`EXP-33-HISTWX`) | `100%` Legitimate `<= origin` (Not Promoted) | `40.86` | `68.20` | `84.73` | `91.84` |
| **Regime B2** | Synthetic Perturbed-Truth NWP Sensitivity Proxy (`+/-2C / +/-8%`) | Non-Operational Proxy (Perturbed Target Truth) | `35.71` | `60.49` | `80.15` | `59.25` |
| **Regime C** | Oracle Observed Target-Day Weather (`hour.csv` raw weather) | Non-Operational Oracle Leakage Upper Bound Only | `35.03` | `57.02` | `78.05` | `48.01` |

*(Why `B1` was not promoted: `lag_24h` demand already absorbs prior-day weather while adding causal weather raised 28d MAE `39.92 -> 40.86`; `EXP-33-HISTWX` also raised Fold-2 runtime `+70%`. `B2` illustrates potential uplift if archived NWP forecasts existed, but is excluded operationally because UCI lacks NWP archives.)*

### 2. Pre-Test Hyperparameter & Feature Tuning (`<= 2012-12-03`)
Across `19` chronological pre-test runs (`tuning_summary.json`):

| Tuning Dimension | Winning Choice | Baseline / Alternatives Tested | Pre-Test Validation Metric |
| :--- | :--- | :--- | :--- |
| History Window Length | `365-day rolling` | Expanding, `180d`, `90d`, `28d` | Avoided 2011 startup growth drift |
| Lag & Rolling Structure | `[24, 168, 336]` + origin rolling stats | `[24, 168]`, `[24, 48, 72, 168]` | Lowest rolling-origin lag error |
| Tree & Causal Recency (`TUNE-R5`) | `max_leaf_nodes=45`, `lr=0.07`, `max_iter=160`, `min_samples_leaf=15`, `l2=1.0`, `max_bins=128`, `150d` half-life | Unregularized & unweighted `TUNE-C4` (`56.14`) | `val_mae = 53.84` (`88.28` RMSE) |

### 3. Representative 4-Day Granular Perturbation Breakdown
Alongside the 28-day coherent concept-group suite, the 27 individual-lag diagnostic probes across `[12-04, 12-14, 12-25, 12-31]` preserve **`16 PASS, 5 FAIL, 2 INCONCLUSIVE, 4 INVALID_TEST`** (`16/21 = 76.2%` valid conclusive agreement), explicitly surfacing isolated feature-correlation boundaries without hiding failed probes.

</details>

---

## Demo Video

The repository includes a 4:15 voice-over walkthrough script covering all 6 required evaluation beats inside the live Streamlit application (zero slides): [demo/demo_script.md](demo/demo_script.md) (with pointer [docs/demo_script.md](docs/demo_script.md)), [demo/recording_checklist.md](demo/recording_checklist.md), and [demo/video_link.md](demo/video_link.md).

---

## Reproducibility Command Center

All local workflows use `uv` so Python `3.12` dependencies resolve deterministically from [uv.lock](uv.lock) and [pyproject.toml](pyproject.toml). Leaving `MOBILITY_DATABASE_URL` unset triggers automatic SQLite persistence locally, while setting it connects cleanly to PostgreSQL/Supabase (`supabase/` migrations). Launching `uv run streamlit run app/Home.py` also runs the FastAPI prediction & What-If service automatically in-process when no external `uvicorn` server is started.

```powershell
# 1. Clone canonical repository & install locked dependencies
git clone https://github.com/rohitam26/mobility-demand-modeling-system.git
cd mobility-demand-modeling-system
uv sync

# 2. Validate dataset integrity & execute FastAPI + Streamlit locally
uv run python scripts/validate_data.py --csv data/sample/hour_sample.csv --check-only
uv run uvicorn mobility_demand.api.app:app --host 127.0.0.1 --port 8000
uv run streamlit run app/Home.py

# 3. Regenerate reports, 1-page PDF writeup & figures
uv run python scripts/run_weather_ablation.py
uv run python scripts/run_explanation_validation.py
uv run python scripts/generate_writeup_pdf.py
uv run python scripts/generate_comparison_visuals.py

# 4. Run full verification suite (tests, lint, formatting, security)
uv run pytest -v
uv run ruff check .
uv run ruff format --check .
uv run python scripts/security_audit.py
```

<details>
<summary>FastAPI Endpoints, Technology Stack & Repository Structure</summary>

- **API Endpoints ([src/mobility_demand/api/routes.py](src/mobility_demand/api/routes.py)):** `GET /health`, `GET /models`, `POST /forecasts`, `GET /forecasts`, `GET /forecasts/{id}`, `GET /forecasts/{id}/explanations`, `POST /forecasts/{id}/perturbations`, `GET /scenarios`, `POST /scenarios`, `GET /scenarios/{id}`.
- **Containers:** PostgreSQL (`db`), FastAPI (`api`), and Streamlit (`web`) defined in [docker-compose.yml](docker-compose.yml) and [Dockerfile](Dockerfile).
- **Stack:** Python `3.12`, `scikit-learn`, `statsmodels`, `shap`, `pandas`, `numpy`, `joblib`, `fastapi`, `uvicorn[standard]`, `pydantic`, `sqlalchemy`, `psycopg[binary]`, `streamlit`, `plotly`, `matplotlib`, `httpx`, `pytest`, `ruff`, GitHub Actions (`.github/`).
- **Directories:** `app/` (Streamlit pages & HTTP client), `artifacts/` (frozen parquet & calibrator), `data/` (`hour.csv` + sample CSV), `demo/`, `docs/`, `experiments/`, `reports/` (`weather_ablation.csv`, `explanation_validation.json`, figures & screenshots), `scripts/`, `src/mobility_demand/`, `supabase/`, `tests/`.

</details>

---

## Known Limitations & License

- **Excluded Target-Day Weather:** Regime A excludes realized target-day UCI weather at `(D-1) 23:00` to preserve origin causality (`95.30` MAE on `weathersit >= 3` storms; causal prior weather `Regime B1` `42.50 MAE` did not beat `Regime A`, while non-operational proxy `Regime B2` `35.87 MAE` illustrates potential value only if real NWP archives were available).
- **Source Dataset Gaps & Calendar Nuance:** UCI `hour.csv` contains `165` missing timestamps (`2` in December holdout: `12-24 04:00` and `12-25 03:00`) and encodes Christmas Eve (`2012-12-24`) as `workingday=1, holiday=0`.
- **Aggregate Scope:** Forecasts and VerifyMe buffers govern city-wide hourly rentals and do not invent per-station dock counts or routing paths ([docs/FINAL_KNOWN_LIMITATIONS.md](docs/FINAL_KNOWN_LIMITATIONS.md)).
- **License:** Distributed under the terms in [LICENSE](LICENSE).
