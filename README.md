![Mobility Demand Modeling System: Leakage-Free 24-Hour-Ahead Bike-Share Forecasting](docs/assets/project_banner.svg)

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI Backend](https://img.shields.io/badge/FastAPI-REST_API-009688?logo=fastapi&logoColor=white)
![Streamlit 4 Pages](https://img.shields.io/badge/Streamlit-4_Pages-FF4B4B?logo=streamlit&logoColor=white)
![Package Manager uv](https://img.shields.io/badge/uv-locked-5A45FF)
![License MIT](https://img.shields.io/badge/License-MIT-green)

**Overview:** A leakage-free, explainable 24-hour-ahead bike-share demand forecasting and capacity planning platform built on the [UCI Bike Sharing hourly dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) (`17,379` rows, 2011–2012). Every evening at `23:00:00`, a FastAPI + PostgreSQL/SQLite backend serves joint next-day hourly predictions (`00:00–23:00`), model-faithful explanations, pre-test calibrated 80% uncertainty bands, live counterfactual perturbation checks, and hypothetical capacity stress tests to a 4-page Streamlit dashboard.

| Highlight Metric (Untouched 28-Day Holdout: `2012-12-04` to `2012-12-31`, `670` Observed / `672` Slots) | Verified Result |
|---|---|
| **Selected Model (`hist_gradient_boosting`, `TUNE-C4`)** | **`41.1099` MAE** \| **`68.2840` RMSE** (`-34.6%` MAE vs. Seasonal Naive `62.8776`) |
| **Public Holiday Accuracy (`2012-12-25` Christmas Day)** | **`35.34` MAE** (`-82.1%` vs. Seasonal Naive `197.35` MAE) |
| **Out-of-Sample 80% Prediction Interval Coverage** | **`86.42%`** (`mean width = 159.36` rides/hr; pre-test calibration `78.51%`) |
| **CPU Pipeline Runtime (`< 600s` budget)** | **`199.46s`** frozen baseline (`302.11s` Phase 0 independent repro; `max_pred_diff = 0.000000`) |

**Quick Launch:** `uv sync --locked --dev`, `uv run python scripts/download_data.py`, then `uv run streamlit run app/Home.py` (or run `uv run python scripts/run_api.py` + Streamlit separately / `docker compose up --build`).  
**Demo Video:** [See `demo/video_link.md`](demo/video_link.md) (*pending user live recording using [`demo/demo_script.md`](demo/demo_script.md)*).

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [System Architecture](#system-architecture)
- [Dataset Information & Leakage Prevention](#dataset-information--leakage-prevention)
- [Forecasting Methodology, Tuning & Model Selection](#forecasting-methodology-tuning--model-selection)
- [Explainability, Uncertainty & Validation](#explainability-uncertainty--validation)
- [Operator Planning & Scope Boundaries](#operator-planning--scope-boundaries)
- [Installation, Environment & Database Setup](#installation-environment--database-setup)
- [Running API, Streamlit & Docker](#running-api-streamlit--docker)
- [Testing & Verification](#testing--verification)
- [Screenshots & Demo Kit](#screenshots--demo-kit)
- [Project Structure & Documentation](#project-structure--documentation)
- [Known Limitations](#known-limitations)
- [License](#license)

---

## Problem Statement

City bike-share operations coordinators need reliable 24-hour-ahead hourly demand forecasts every night prior to morning (`08:00`) and evening (`17:00–18:00`) commute peaks. Standard naive repeat rules (`t - 168h`) fail sharply on public holidays (`197.35` MAE on Dec 25), univariate seasonal decomposition lacks calendar awareness (`67.3867` MAE), and many ML benchmarks leak realized target-day weather measurements unavailable when planning decisions are made.

This system enforces a strict **single forecast origin** at $t_0(D) = (D - 1)\ 23{:}00{:}00$, excludes target-day observed weather and demand structurally (`LeakageError`), and pairs accurate predictions with model-faithful natural-language attributions, pre-test empirical intervals, and aggregate operational staging recommendations.

---

## System Architecture

The application uses a clean 3-tier architecture (see [`docs/FINAL_SYSTEM_ARCHITECTURE.md`](docs/FINAL_SYSTEM_ARCHITECTURE.md)) with zero duplicated ML logic in the UI:

```mermaid
flowchart LR
    Ops["Operations Coordinator / Reviewer"] --> UI["4-Page Streamlit App<br/>Home | Operator Planning | Model Lab | Trust"]
    UI -->|"MobilityAPIClient<br/>(HTTP or ASGI)"| API["FastAPI REST Backend<br/>10 Endpoints (src/mobility_demand/api/)"]
    API --> Domain["Frozen Domain Engine<br/>Contract, Models, TreeSHAP, Calibrator, Advisor"]
    API --> DB["PostgreSQL (Supabase) / SQLite Fallback<br/>Migrations 0001..0004"]
    Domain --> Frozen["Frozen Read-Only Artifacts<br/>data/raw/hour.csv | artifacts/evaluation/ | reports/"]
```

---

## Dataset Information & Leakage Prevention

- **Dataset:** Fanaee-T, Hadi (2013), *UCI Bike Sharing Dataset* ([`data/raw/hour.csv`](data/raw/hour.csv)): **`17,379` rows**, `18` columns spanning `2011-01-01 00:00:00` to `2012-12-31 23:00:00`, SHA-256 `e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f`.
- **Gap Honesty:** Out of `17,544` hourly slots across two years, `165` timestamps are absent (`2` inside pre-test calibration `2012-11-08 03:00`, `2012-11-29 03:00`; `2` inside final 28-day holdout `2012-12-24 04:00`, `2012-12-25 03:00` -> `670` observed / `672` slots). Missing actuals are never fabricated.
- **Strict Forecast Origin (`(D - 1) 23:00:00`):** Enforced by [`src/mobility_demand/features/contract.py`](src/mobility_demand/features/contract.py) (`assert_forecast_origin_integrity`) and tested in [`tests/leakage/test_leakage_prevention.py`](tests/leakage/test_leakage_prevention.py) (`6` tests). Target-day realized weather (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) and target counts (`cnt`, `casual`, `registered`) raise `LeakageError` (and HTTP `422` via FastAPI). See [`docs/FORECAST_INPUT_AND_LEAKAGE_POLICY.md`](docs/FORECAST_INPUT_AND_LEAKAGE_POLICY.md).

---

## Forecasting Methodology, Tuning & Model Selection

### Untouched 28-Day Holdout Comparison (`2012-12-04` to `2012-12-31`, `refit_every_n_days = 1`)

Source: [`reports/model_comparison.csv`](reports/model_comparison.csv) & [`reports/evaluation_summary.json`](reports/evaluation_summary.json) (reproduced bit-for-bit in [`docs/BASELINE_REPRODUCTION_REPORT.md`](docs/BASELINE_REPRODUCTION_REPORT.md) with `max_pred_diff = 0.000000` across all `2,016` forecast slots).

| Model | Family | Overall MAE | Overall RMSE | Peak (`08,17,18`) MAE | Holiday (`Dec 25`) MAE | Frozen Wall (s) | Repro Wall (s) | Selected |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| **`hist_gradient_boosting`** (`TUNE-C4`) | Feature-Based ML | **41.1099** | **68.2840** | **84.17** | **35.34** | 94.81 | 195.12 | **Yes** |
| `seasonal_naive_weekly` (`t - 168h`) | Seasonal Baseline | 62.8776 | 110.1835 | 134.58 | 197.35 | 2.00 | 4.86 | No |
| `classical_mstl_arima` (`MSTL(24,168)+ARIMA`) | Classical Series | 67.3867 | 101.3570 | 129.24 | 188.67 | 65.65 | 52.75 | No |

### Pre-Test Tuning & Model Selection Rationale
- **Pre-Test Tuning (`2012-11-06`–`2012-12-03`, `14` runs in [`experiments/results/tuning_experiments.csv`](experiments/results/tuning_experiments.csv)):** Tuned three dimensions without touching holdout data — history length (`365d` beat Expanding/`180d`/`90d`/`28d`), lag/rolling configuration (`[24, 168, 336]` + rolling beat `[24, 168]` by `-3.43` MAE), and tree complexity (`TUNE-C4`: `max_leaf_nodes=31`, `learning_rate=0.10`, `max_iter=150`, `min_samples_leaf=20`, `l2_regularization=0.5`, validation `MAE = 56.1364`).
- **Selection Rationale:** `HistGBR (TUNE-C4)` wins overall MAE (`-34.6%` vs. baseline), RMSE, commute peaks, and holiday drops while maintaining fast daily CPU refitting and exact `TreeSHAP` explainability. See [`docs/model_selection.md`](docs/model_selection.md) and [`docs/EVALUATION.md`](docs/EVALUATION.md).

---

## Explainability, Uncertainty & Validation

- **Model-Specific Attributions ([`docs/EXPLANATION_METHOD_WRITEUP.md`](docs/EXPLANATION_METHOD_WRITEUP.md)):**
  - `hist_gradient_boosting`: Exact `TreeSHAP` grouped into 5 jargon-free domain drivers (`reconciliation < 1e-2`), persisted cleanly alongside the trailing 56-day comparable historical baseline (`EX-01`, [`docs/EXPLAINABILITY_PERSISTENCE.md`](docs/EXPLAINABILITY_PERSISTENCE.md)).
  - `seasonal_naive_weekly`: Exact `t - 168h` timestamp lookup + documented pre-origin fallback rules.
  - `classical_mstl_arima`: Explicit `ARIMA trend + 24h daily + 168h weekly` decomposition.
- **Empirical 80% Uncertainty:** Pre-test hourly residual quantiles (`78.51%` in-calibration) achieve **`86.42%` out-of-sample 80% coverage** (`159.36` mean width). Holiday and anomaly alerts evaluate strictly forecast-time calendar/history signals.
- **Counterfactual Validation (`reports/explanation_validation.json` & FastAPI `/forecasts/{id}/perturbations`):** Across `27` offline checks on `Dec 04, 14, 25, 31`: **`14 PASS, 8 FAIL, 1 INCONCLUSIVE, 4 INVALID_TEST`** (`63.6%` valid conclusive pass rate — `3/3` holiday schedule toggles pass; `Trailing 7-day regime uplift` fails due to non-monotonic tree splits across correlated lags and is preserved honestly). Live perturbations execute via FastAPI (`EX-02`, [`docs/PERTURBATION_API.md`](docs/PERTURBATION_API.md)).

---

## Operator Planning & Scope Boundaries

- **Supported Scope ([`docs/OPERATOR_PLANNING_SCOPE.md`](docs/OPERATOR_PLANNING_SCOPE.md)):** City-wide hourly rental volume (`cnt`), top-3 peak demand periods, pre-peak preparation windows (`T - 1h`), overnight/midday rebalancing staging windows, and **hypothetical capacity stress tests** (`POST /scenarios` enforcing `is_hypothetical = TRUE` for shortage `> 100%` and surplus `< 70%` utilization simulations).
- **Strict Prohibitions:** Never fabricates station-level dock counts, origin–destination trips, GPS bike telemetry, EV battery SoC, battery swap logs, or maintenance tickets.

---

## Installation, Environment & Database Setup

Requires Python `3.12` (verified locally on `3.12.16`) and [`uv`](https://docs.astral.sh/uv/).

```powershell
# 1. Install pinned dependencies
uv sync --locked --dev

# 2. Download & validate the immutable UCI Bike Sharing dataset
uv run python scripts/download_data.py
uv run python scripts/validate_data.py

# 3. Copy environment template (keep SUPABASE_DB_URL empty for local SQLite fallback)
Copy-Item .env.example .env
```

- **Database Migrations ([`docs/DATABASE_AND_MIGRATIONS.md`](docs/DATABASE_AND_MIGRATIONS.md)):** Apply ordered SQL migrations `supabase/migrations/202612050001..0004.sql` against PostgreSQL (`SUPABASE_DB_URL` or local Docker Postgres), or run automatically with SQLite dev fallback + automatic `EX-01` schema upgrades (`uv run python -m mobility_demand.db.migrate`).

---

## Running API, Streamlit & Docker

### Option A — Single-Process Streamlit (`in-process FastAPI ASGI` + SQLite fallback)
```powershell
uv run streamlit run app/Home.py
```

### Option B — Multi-Service Local HTTP Mode
```powershell
# Terminal 1: FastAPI REST backend (:8000, OpenAPI at /docs)
uv run python scripts/run_api.py

# Terminal 2: 4-Page Streamlit dashboard (:8501)
$env:MOBILITY_API_BASE_URL = "http://127.0.0.1:8000"
uv run streamlit run app/Home.py --server.port 8501
```

### Option C — Docker Compose Stack (`db` + `api` + `web`)
```powershell
docker compose up --build
```
*(Compose YAML & Dockerfile syntax/healthchecks are validated in `tests/unit/test_api.py`; Docker Engine is not installed on the current audit host to run `docker build` live.)*

---

## Testing & Verification

Run all verification commands:

```powershell
uv pip check
uv run ruff check .
uv run ruff format --check .
uv run python scripts/validate_data.py
uv run python scripts/security_audit.py
uv run pytest -v
```

- **Latest Verified Outcomes ([`docs/FINAL_VERIFICATION_REPORT.md`](docs/FINAL_VERIFICATION_REPORT.md)):** `42 passed` (`unit`, `leakage`, `explainability`, `db`, `api`, 4-page `AppTest`), `ruff` lint/format clean, `77` packages compatible, data validation passed (`17,379` rows), security audit clean across tracked files & Git history, and all 7 frozen artifact SHA-256 digests unchanged.
- **GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):** Runs `uv pip check`, `ruff check .`, `ruff format --check .`, tracked sample dataset validation (`scripts/validate_data.py --csv data/sample/hour_sample.csv --check-only`), `scripts/security_audit.py`, package import check, and `uv run pytest`.

---

## Screenshots & Demo Kit

- **Verified Existing UI Captures:**
  - [`reports/screenshots/01_forecast_explorer.png`](reports/screenshots/01_forecast_explorer.png) — Forecast Explorer (`app/Home.py`)
  - [`reports/screenshots/02_model_laboratory.png`](reports/screenshots/02_model_laboratory.png) — Model Laboratory (`app/pages/02_Model_Laboratory.py`)
  - [`reports/screenshots/03_explanation_and_trust.png`](reports/screenshots/03_explanation_and_trust.png) — Explanation & Trust Center (`app/pages/03_Explanation_and_Trust.py`)

![Forecast Explorer dashboard showing predicted versus observed demand with 80 percent interval](reports/screenshots/01_forecast_explorer.png)

*(Note: Fresh captures for baseline switch, holiday Dec 25, `01_Operator_Planning`, and interactive `EX-02` perturbation views are ready in [`demo/demo_script.md`](demo/demo_script.md) & [`demo/recording_checklist.md`](demo/recording_checklist.md); automated Chrome DevTools capture could not run locally because Chrome remote debugging `DevToolsActivePort` was not active.)*

---

## Project Structure & Documentation

- **Complete Registry:** [`docs/FINAL_PROJECT_STRUCTURE.md`](docs/FINAL_PROJECT_STRUCTURE.md) & [`docs/FINAL_SUBMISSION_INVENTORY.md`](docs/FINAL_SUBMISSION_INVENTORY.md)
- **Phase 0 Audit & Architecture Docs:** [`docs/FINAL_ASSIGNMENT_REQUIREMENTS_TRACEABILITY.md`](docs/FINAL_ASSIGNMENT_REQUIREMENTS_TRACEABILITY.md), [`docs/BASELINE_REPRODUCTION_REPORT.md`](docs/BASELINE_REPRODUCTION_REPORT.md), [`docs/FINAL_SYSTEM_ARCHITECTURE.md`](docs/FINAL_SYSTEM_ARCHITECTURE.md), [`docs/TECHNICAL_DECISION_LOG.md`](docs/TECHNICAL_DECISION_LOG.md), [`docs/API_AND_BACKEND.md`](docs/API_AND_BACKEND.md), [`docs/EXPLAINABILITY_PERSISTENCE.md`](docs/EXPLAINABILITY_PERSISTENCE.md), [`docs/PERTURBATION_API.md`](docs/PERTURBATION_API.md).

---

## Known Limitations

Full details in [`docs/FINAL_KNOWN_LIMITATIONS.md`](docs/FINAL_KNOWN_LIMITATIONS.md): no day-ahead NWP weather feeds (`weathersit=3` storm slice `95.30` MAE), `165` UCI historical gaps, `8` genuine counterfactual sensitivity failures on non-monotonic tree splits (`14/22` conclusive pass rate), strictly network-wide aggregate planning assumptions (`is_hypothetical = TRUE`), local SQLite fallback when `SUPABASE_DB_URL` is absent (`BLOCKED BY CREDENTIALS` for Supabase Cloud), and pending user live demo video recording.

---

## License

Distributed under the [MIT License](LICENSE).
