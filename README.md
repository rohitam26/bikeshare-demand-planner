![Mobility Demand Modeling System: Leakage-Free 24-Hour-Ahead Bike-Share Forecasting](docs/assets/project_banner.svg)

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI Backend](https://img.shields.io/badge/FastAPI-REST_API-009688?logo=fastapi&logoColor=white)
![Streamlit 4 Pages](https://img.shields.io/badge/Streamlit-4_Pages-FF4B4B?logo=streamlit&logoColor=white)
![Package Manager uv](https://img.shields.io/badge/uv-locked-5A45FF)
![License MIT](https://img.shields.io/badge/License-MIT-green)

# Bike-Share Demand Planner with Explainable Forecasts (`Mobility Demand Modeling System`)

This project implements a leakage-free, 24-hour-ahead bike-share demand forecasting and operations planning application on the [UCI Bike Sharing hourly dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) (`17,379` rows, 2011–2012). Every evening at `(D - 1) 23:00:00`, the backend generates all `24` hourly forecasts for day `D`, pairs them with model-faithful explanations and pre-test calibrated `80%` prediction intervals, and serves a 4-page Streamlit interface for day-ahead review and hypothetical fleet capacity planning.

- **One-Page Explanation Methodology Write-Up:** [`docs/EXPLANATION_METHOD_WRITEUP.md`](docs/EXPLANATION_METHOD_WRITEUP.md) *(how explanations work, model limitations, and how I validated them)*.
- **Demo Walkthrough & Recording Guide:** [`demo/demo_script.md`](demo/demo_script.md) and [`demo/recording_checklist.md`](demo/recording_checklist.md) *(video link in [`demo/video_link.md`](demo/video_link.md) — pending my final screen recording)*.

| Untouched 28-Day Holdout (`2012-12-04` to `2012-12-31`, `670` Observed / `672` Slots) | Verified Result |
|---|---|
| **Selected Model (`hist_gradient_boosting`, `TUNE-C4`)** | **`41.1099` MAE** \| **`68.2840` RMSE** (`-34.6%` MAE vs. Seasonal Naive `62.8776`) |
| **Public Holiday Accuracy (`2012-12-25` Christmas Day)** | **`35.34` MAE** (`-82.1%` vs. Seasonal Naive `197.35` MAE) |
| **Out-of-Sample 80% Prediction Interval Coverage** | **`86.42%`** (`mean width = 159.36` rides/hr; pre-test calibration `78.51%`) |
| **CPU Evaluation Runtime (`< 600s` limit)** | **`199.46s`** frozen run (`302.11s` independent Phase 0 repro; `max_pred_diff = 0.000000`) |

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [System Architecture](#system-architecture)
- [Dataset and Leakage Prevention](#dataset-and-leakage-prevention)
- [Forecasting, Tuning & Model Selection](#forecasting-tuning--model-selection)
- [Explainability, Uncertainty & Perturbation Validation](#explainability-uncertainty--perturbation-validation)
- [Operator Planning & Scope Boundaries](#operator-planning--scope-boundaries)
- [Installation, Environment & Database Setup](#installation-environment--database-setup)
- [Running FastAPI, Streamlit & Docker](#running-fastapi-streamlit--docker)
- [Testing & Verification Status](#testing--verification-status)
- [Screenshots & Demo Preparation](#screenshots--demo-preparation)
- [Known Limitations](#known-limitations)
- [License](#license)

---

## Problem Statement

Bike-share operations teams prepare morning (`08:00`) and evening (`17:00–18:00`) commute coverage before the operating day starts. Simple weekly repeat baselines (`t - 168h`) miss public holidays badly (`197.35` MAE on Dec 25), univariate seasonal smoothing lacks calendar indicators (`67.3867` MAE), and evaluating models with realized target-day UCI weather leaks future observations that do not exist at `23:00` the night before.

My goal was to enforce a strict `(D - 1) 23:00:00` forecast origin across three genuinely different model families, quantify daily and peak-hour drivers in plain operator language, report perturbation checks honestly without hiding failures, and connect the dashboard to a persistent FastAPI + SQL backend.

---

## System Architecture

The application keeps all forecasting, explanation, uncertainty, and perturbation logic in `src/mobility_demand/` behind FastAPI (`10` routes), while the 4-page Streamlit app consumes the backend through `app/components/api_client.py` (see [`docs/FINAL_SYSTEM_ARCHITECTURE.md`](docs/FINAL_SYSTEM_ARCHITECTURE.md)):

```mermaid
flowchart LR
    User["Operations Reviewer"] --> UI["4-Page Streamlit Dashboard<br/>Home | Operator Planning | Model Lab | Trust"]
    UI -->|"MobilityAPIClient<br/>(HTTP or In-Process ASGI)"| API["FastAPI Backend<br/>src/mobility_demand/api/"]
    API --> Core["Frozen Forecasting & XAI Engine<br/>Contract, Models, TreeSHAP, Calibrator, Advisor"]
    API --> DB["PostgreSQL (Supabase / Docker)<br/>or Local SQLite Fallback"]
    Core --> Artifacts["Frozen Data & Evaluation Artifacts<br/>data/raw/hour.csv | artifacts/evaluation/ | reports/"]
```

---

## Dataset and Leakage Prevention

- **Dataset ([`data/raw/hour.csv`](data/raw/hour.csv)):** `17,379` hourly aggregate rows (`2011-01-01 00:00:00` to `2012-12-31 23:00:00`, `18` columns), SHA-256 `e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f`.
- **Preserved Historical Gaps:** `165` hourly timestamps are absent in the raw archive (`2` during pre-test calibration on `2012-11-08 03:00` and `2012-11-29 03:00`; `2` inside the 28-day holdout on `2012-12-24 04:00` and `2012-12-25 03:00`, leaving `670` observed ground-truth rows out of `672` holdout slots). Missing counts are never fabricated.
- **Origin & Weather Policy ([`docs/FORECAST_INPUT_AND_LEAKAGE_POLICY.md`](docs/FORECAST_INPUT_AND_LEAKAGE_POLICY.md)):** [`src/mobility_demand/features/contract.py`](src/mobility_demand/features/contract.py) asserts `max(history.timestamp) <= (D - 1) 23:00:00 < min(target.timestamp)` and blocks realized target-day weather (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) and target counts (`cnt`, `casual`, `registered`) via `LeakageError` (mapped to HTTP `422` in FastAPI). Verified by `6` adversarial tests in [`tests/leakage/test_leakage_prevention.py`](tests/leakage/test_leakage_prevention.py).

---

## Forecasting, Tuning & Model Selection

### Untouched 28-Day Holdout Comparison (`2012-12-04` to `2012-12-31`, Daily Refit `refit_every_n_days = 1`)

All metrics below come from [`reports/model_comparison.csv`](reports/model_comparison.csv) & [`reports/evaluation_summary.json`](reports/evaluation_summary.json) and were independently reproduced in memory in [`docs/BASELINE_REPRODUCTION_REPORT.md`](docs/BASELINE_REPRODUCTION_REPORT.md) with **`max_pred_diff = 0.000000`** across all `2,016` forecast rows:

| Model (`model_key`) | Family | Overall MAE | Overall RMSE | Peak (`08,17,18`) MAE | Holiday (`Dec 25`) MAE | Frozen Wall (s) | Phase 0 Repro Wall (s) | Selected |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| **`hist_gradient_boosting`** (`TUNE-C4`) | Feature-Based ML | **41.1099** | **68.2840** | **84.17** | **35.34** | 94.81 | 195.12 | **Yes** |
| `seasonal_naive_weekly` (`t - 168h`) | Seasonal Baseline | 62.8776 | 110.1835 | 134.58 | 197.35 | 2.00 | 4.86 | No |
| `classical_mstl_arima` (`MSTL(24,168)+ARIMA(2,0,1)`) | Classical Time-Series | 67.3867 | 101.3570 | 129.24 | 188.67 | 65.65 | 52.75 | No |

### Pre-Test Tuning & Selection Decisions
- **14 Pre-Test Tuning Runs (`2012-11-06`–`2012-12-03` in [`experiments/results/tuning_experiments.csv`](experiments/results/tuning_experiments.csv)):** Evaluated history length (`Expanding`, `365d`, `180d`, `90d`, `28d`), lag configurations (`F1..F4`), and tree complexity/regularization (`C1..C5`). Winner **`TUNE-C4`** (`history_days=365`, `lags=[24, 168, 336]` + rolling stats + cyclic calendar, `max_leaf_nodes=31`, `learning_rate=0.10`, `max_iter=150`, `min_samples_leaf=20`, `l2_regularization=0.5`, validation `MAE = 56.1364`).
- **Why `HistGBR` (`TUNE-C4`) Was Kept:** Lowest overall MAE (`-34.6%` vs. baseline), RMSE, peak MAE, and Dec 25 holiday MAE, fast daily CPU refit, and exact `TreeSHAP` explanations. Pre-test feature/residual/blending ablations (`EXP-33`–`EXP-36` in [`reports/advanced_experiments/`](reports/advanced_experiments/advanced_experiments.json)) were evaluated without touching holdout data ([`docs/model_selection.md`](docs/model_selection.md)).
- **No-Oracle Weather Policy & `EXP-33-HISTWX` Trade-Off:** Target-day observed UCI weather (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) is unavailable at `(D - 1) 23:00` and excluding it prevents oracle leakage. Adding strictly pre-origin historical weather lags (`t - 24h` + 24h mean temp in `EXP-33-HISTWX`) lowered Fold 1 MAE (`49.9149 -> 49.1016`) and Fold 2 MAE (`56.1364 -> 55.1229`), yet raised Fold 2 RMSE slightly (`89.8529 -> 89.9709`) and increased runtime `+69.7%` (`14.410s -> 24.459s`), so I kept the zero-sensor-dependency `TUNE-C4` baseline unchanged.

---

## Explainability, Uncertainty & Perturbation Validation

Read the full standalone write-up in **[`docs/EXPLANATION_METHOD_WRITEUP.md`](docs/EXPLANATION_METHOD_WRITEUP.md)**:
- **Model-Specific Attributions:** `HistGBR` uses grouped `TreeSHAP` (`reconciliation_abs_error < 1e-2`) compared alongside a trailing 56-day comparable day-type average; `SeasonalNaiveBaseline` cites exact `t - 168h` timestamps/fallbacks; `ClassicalMSTLArimaForecaster` decomposes exact `ARIMA trend + 24h daily + 168h weekly` terms. Database persistence (`EX-01`, [`docs/EXPLAINABILITY_PERSISTENCE.md`](docs/EXPLAINABILITY_PERSISTENCE.md)) stores model expected values and historical comparable baselines independently.
- **Pre-Test Residual Intervals & Reliability Warnings:** Hour-specific `[q10, q90]` quantiles fitted strictly on pre-test validation residuals (`78.51%` in-calibration) deliver **`86.42%` out-of-sample 80% coverage** (`159.36` mean width). Holiday and volatile-day alerts inspect strictly pre-origin signals.
- **Perturbation Validation ([`reports/explanation_validation.json`](reports/explanation_validation.json) & FastAPI `EX-02`):** Following `commit 6d33360`, mutating pre-origin historical demand (`history <= origin`) and rebuilding all dependent lags/rolling statistics via `build_features` improved valid conclusive agreement from **`13 / 27` (`48.1%`)** to **`14 PASS, 8 FAIL, 1 INCONCLUSIVE, 4 INVALID_TEST`** (**`63.6%` (`14 / 22`) valid conclusive pass rate**). All `3 / 3` weekday commute holiday toggles pass, while `8` multi-day regime-scaling checks honestly remain `FAIL` due to non-monotonic tree splits across correlated lags. Live UI counterfactual checks run through `POST /forecasts/{id}/perturbations` ([`docs/PERTURBATION_API.md`](docs/PERTURBATION_API.md)), displaying the cited factor and explicit agreement/disagreement verdict.

---

## Operator Planning & Scope Boundaries

- **Operational Views:** [`app/Home.py`](app/Home.py) surfaces a compact **VerifyMe Operational Readiness** status (`AUTO-DISPATCH READY` vs. `HUMAN DISPATCH REVIEW REQUIRED` using calibrated uncertainty & holiday/sparse-regime checks), a **Top-3 Peak Asymmetric Buffer Heuristic** (`[q10, q90]` upside tail preparation), and a **Downloadable 24h Dispatch Sheet (CSV)** preserving missing actuals without fabrication. [`app/pages/01_Operator_Planning.py`](app/pages/01_Operator_Planning.py) adds **hypothetical shortage (`+35%`) / surplus (`-25%`) capacity stress tests** persisted through `POST /scenarios` (`is_hypothetical = TRUE`).
- **Deployment Assessment:** See [`docs/STREAMLIT_CLOUD_DEPLOYMENT_READINESS.md`](docs/STREAMLIT_CLOUD_DEPLOYMENT_READINESS.md) for Streamlit Community Cloud dependency, path, data/artifact, secret, and resource readiness findings.
- **Strict Scope Boundaries ([`docs/OPERATOR_PLANNING_SCOPE.md`](docs/OPERATOR_PLANNING_SCOPE.md)):** Forecasts apply to system-wide aggregate rentals (`cnt`) only; the dataset contains no station dock inventories, OD flows, bike GPS telemetry, EV battery states, or repair logs.

---

## Installation, Environment & Database Setup

Requires Python `3.12` (tested on `3.12.16`) and [`uv`](https://docs.astral.sh/uv/).

```powershell
# 1. Install pinned runtime & dev dependencies
uv sync --locked --dev

# 2. Download UCI dataset & verify schema/integrity
uv run python scripts/download_data.py
uv run python scripts/validate_data.py

# 3. Copy environment template (leave SUPABASE_DB_URL blank to use local SQLite fallback)
Copy-Item .env.example .env
```

- **Database Setup ([`docs/DATABASE_AND_MIGRATIONS.md`](docs/DATABASE_AND_MIGRATIONS.md)):** Ordered PostgreSQL migrations live in [`supabase/migrations/`](supabase/migrations/) (`0001` schema, `0002` RLS, `0003` reference seeds, `0004` `EX-01` baselines). When `SUPABASE_DB_URL` is unset, `uv run python -m mobility_demand.db.migrate` initializes and upgrades a local SQLite database (`artifacts/local_mobility_dev.db`).

---

## Running FastAPI, Streamlit & Docker

### Option A — Single-Process Streamlit (In-Process FastAPI ASGI + SQLite Fallback)
```powershell
uv run streamlit run app/Home.py
```

### Option B — Separate FastAPI & Streamlit Terminals (Local HTTP Mode)
```powershell
# Terminal 1: FastAPI backend (:8000, Swagger docs at /docs)
uv run python scripts/run_api.py

# Terminal 2: 4-Page Streamlit app (:8501)
$env:MOBILITY_API_BASE_URL = "http://127.0.0.1:8000"
uv run streamlit run app/Home.py --server.port 8501
```

### Option C — Docker Compose Stack (`db` + `api` + `web`)
```powershell
docker compose up --build
```
*(Static configuration in [`Dockerfile`](Dockerfile) and [`docker-compose.yml`](docker-compose.yml) is validated in `tests/unit/test_api.py`; Docker Engine was not installed on my local Windows host to run container startup tests live.)*

---

## Testing & Verification Status

Run the verification suite:

```powershell
uv pip check
uv run ruff check .
uv run ruff format --check .
uv run python scripts/validate_data.py --csv data/sample/hour_sample.csv --check-only
uv run python scripts/security_audit.py
uv run pytest -v
```

- **Locally Verified:** `42 passed` in `pytest` (unit, leakage, explainability, DB migrations & upgrades, `EX-01`/`EX-02` API checks, 4-page Streamlit `AppTest`), `ruff check/format` clean, `77` packages compatible (`uv pip check`), sample & raw CSV validation passed, `security_audit.py` clean across tracked files and Git history, and all 7 frozen SHA-256 checksums preserved ([`docs/FINAL_VERIFICATION_REPORT.md`](docs/FINAL_VERIFICATION_REPORT.md)).
- **Blocked / Pending Manual Action:** Live Supabase Cloud migration (`SUPABASE_DB_URL` unset locally), live Docker build/startup (no local Docker Engine), updated remote GitHub Actions trigger (pending push from `feat/phase1-supabase-fastapi`), fresh Chrome screenshots `04..06` (`DevToolsActivePort` inactive), and final 3–5 min video recording.

---

## Screenshots & Demo Preparation

- **Verified UI Screenshots:** [`reports/screenshots/01_forecast_explorer.png`](reports/screenshots/01_forecast_explorer.png), [`02_model_laboratory.png`](reports/screenshots/02_model_laboratory.png), [`03_explanation_and_trust.png`](reports/screenshots/03_explanation_and_trust.png) *(earlier 3-view captures; updated 4-page screenshot refresh awaits Chrome remote debugging or interactive recording)*.
- **Demo Kit:** [`demo/demo_script.md`](demo/demo_script.md) (`04:25` script covering leakage policy, normal workday, Top-3 peaks, Seasonal Naive switch, Dec 25 holiday, model comparison/tuning, and live FastAPI counterfactual validation), [`demo/recording_checklist.md`](demo/recording_checklist.md), and [`demo/video_link.md`](demo/video_link.md) *(video URL placeholder — pending recording)*.

![Forecast Explorer dashboard showing predicted versus observed demand with 80 percent interval](reports/screenshots/01_forecast_explorer.png)

---

## Known Limitations

Detailed breakdown in [`docs/FINAL_KNOWN_LIMITATIONS.md`](docs/FINAL_KNOWN_LIMITATIONS.md): no day-ahead weather feeds (`weathersit=3` storm slice `95.30` MAE), `165` UCI historical gaps, `2012-12-24` shoulder-day calendar errors, `8` genuine sensitivity check failures on non-monotonic tree splits (`14 / 22` valid conclusive rate), strictly aggregate city-wide demand scope, and pending remote cloud/Docker/video verification steps listed above.

---

## License

MIT License — see [`LICENSE`](LICENSE). Full chronological engineering log in [`docs/DEVELOPMENT_HISTORY.md`](docs/DEVELOPMENT_HISTORY.md).
