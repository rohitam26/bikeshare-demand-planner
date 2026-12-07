# FastAPI Backend & Operational Persistence Guide

This document covers the **Bike-Share Demand Planner with Explainable Forecasts** FastAPI backend (`src/mobility_demand/api/`), its persistence integration (`src/mobility_demand/db/`), and its 4-page Streamlit consumer (`app/`).

---

## 1. Service Boundaries & Request Flow

```
Streamlit 4-Page UI (Home, 01_Operator_Planning, 02_Model_Laboratory, 03_Explanation_and_Trust)
   │
   ▼
MobilityAPIClient (app/components/api_client.py)
   ├─ HTTP mode (when MOBILITY_API_BASE_URL is set, e.g. http://127.0.0.1:8000 or http://api:8000)
   └─ In-process ASGI mode (default when MOBILITY_API_BASE_URL is unset)
   │
   ▼
FastAPI Routes (src/mobility_demand/api/routes.py)
   │
   ▼
MobilityForecastService (src/mobility_demand/api/service.py)
   ├─ SHA-256 verification of pretest_residual_calibrator.joblib
   ├─ Domain forecast + calibration + explanation + advisor + model-specific perturbations
   └─ ForecastRepository (src/mobility_demand/db/repository.py)
          │
          ▼
   PostgreSQL (SUPABASE_DB_URL / MOBILITY_DATABASE_URL) or Local SQLite Fallback
```

Key guarantees:
- **Zero duplicated ML logic:** Forecast generation, pre-test uncertainty bands, attribution hydration, capacity stress tests, and counterfactual perturbation checks run solely inside FastAPI & the domain engine.
- **Origin & leakage enforcement:** Every endpoint enforces the `(D-1) 23:00` origin contract and rejects forbidden target-day weather/actuals with HTTP `422 Unprocessable Content`.
- **Exact baseline hydration (`EX-01`):** `GET /forecasts/{id}` and `GET /forecasts/{id}/explanations` read independently persisted comparable historical baselines and TreeSHAP expected values cleanly (`docs/EXPLAINABILITY_PERSISTENCE.md`).

---

## 2. Complete REST API Endpoints (`10` Operations)

OpenAPI interactive docs are served at `/docs` and schema at `/openapi.json`.

| Method | Path | Success Code | Purpose |
| --- | --- | --- | --- |
| `GET` | `/health` | `200` | Liveness, DB connectivity check, active dialect (`postgresql` / `sqlite`), model count, `(D-1) 23:00` contract |
| `GET` | `/models` | `200` | Registered forecasting models (`hist_gradient_boosting`, `seasonal_naive_weekly`, `classical_mstl_arima`) & holdout metrics |
| `POST` | `/forecasts` | `201` / `200` | Generate & persist 24h predictions, 80% intervals, explanations, and optional actuals (`200` with `deduplicated: true` on idempotent hit) |
| `GET` | `/forecasts` | `200` | List persisted forecast runs filtered optionally by `target_date` and `model_key` |
| `GET` | `/forecasts/{forecast_id}` | `200` | Retrieve persisted forecast package, 24 hourly bands, reliability assessment, and aggregate advisor actions |
| `GET` | `/forecasts/{forecast_id}/explanations` | `200` | Retrieve persisted daily & peak-hour explanations with independent comparable historical baselines |
| `POST` | `/forecasts/{forecast_id}/perturbations` | `200` | Run model-specific counterfactual perturbations (`lag_168h`, `recent_7d_mean`, `holiday`, `suite`) strictly prior to origin (`EX-02`) |
| `GET` | `/scenarios` | `200` | List persisted hypothetical capacity stress-test scenarios filtered optionally by `base_forecast_run_id` |
| `POST` | `/scenarios` | `201` | Persist a hypothetical planning simulation (`is_hypothetical = true`, `demand_multiplier`, `fleet_capacity`) |
| `GET` | `/scenarios/{scenario_id}` | `200` | Fetch a single persisted hypothetical planning scenario |

### HTTP Error Codes
- **`422 Unprocessable Content`:** Unknown `model_key`, invalid Pydantic bounds, unsupported perturbation factor, or `LeakageError` (e.g., requesting `temp`/`hum`/`cnt` perturbation).
- **`404 Not Found`:** Missing `forecast_id` or `scenario_id`.
- **`503 Service Unavailable`:** Database connection error or uninitialized application state.

---

## 3. Running Locally or via Docker Compose

### Option A — Single-Process Development (Default)
```powershell
uv run streamlit run app/Home.py
```

### Option B — Multi-Service HTTP Mode
```powershell
# Terminal 1: FastAPI backend (:8000)
uv run python scripts/run_api.py

# Terminal 2: Streamlit 4-page UI (:8501)
$env:MOBILITY_API_BASE_URL = "http://127.0.0.1:8000"
uv run streamlit run app/Home.py --server.port 8501
```

### Option C — Docker Compose Stack (`db` + `api` + `web`)
```powershell
docker compose up --build
```
*(Static YAML & Dockerfile healthchecks verified locally; live container build requires Docker Engine.)*
