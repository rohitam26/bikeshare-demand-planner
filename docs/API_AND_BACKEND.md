# FastAPI Backend & Operational Persistence Guide

This document covers the **Mobility Demand Modeling System** FastAPI backend (`src/mobility_demand/api/`) and its integration with Supabase PostgreSQL (or the SQLite fallback) and the Streamlit operations dashboard.

---

## 1. Service Boundaries & Request Flow

```
Streamlit UI (app/Home.py, app/pages/*)
   │
   ▼
MobilityAPIClient (app/components/api_client.py)
   ├─ HTTP mode (when MOBILITY_API_BASE_URL is set, e.g. http://127.0.0.1:8000)
   └─ In-process ASGI mode (default when MOBILITY_API_BASE_URL is unset)
   │
   ▼
FastAPI Routes (src/mobility_demand/api/routes.py)
   │
   ▼
MobilityForecastService (src/mobility_demand/api/service.py)
   ├─ SHA-256 verification of pretest_residual_calibrator.joblib
   ├─ Domain forecast + calibration + explanation + advisor calls
   └─ ForecastRepository (src/mobility_demand/db/repository.py)
          │
          ▼
   Supabase PostgreSQL (SUPABASE_DB_URL) / Local SQLite Fallback
```

Key design rules:
- **Zero duplicated ML logic:** Streamlit delegates forecast execution, uncertainty interval calculation, non-causal attribution, and capacity stress testing to FastAPI.
- **Origin & leakage preservation:** Every API forecast preserves the strict `(D-1) 23:00` forecast origin and propagates any `LeakageError` as HTTP `422 Unprocessable Content`.
- **No silent fake metrics:** `POST /scenarios` always enforces `is_hypothetical = true` at both Pydantic schema and PostgreSQL `CHECK` constraint levels.

---

## 2. REST API Endpoints

Interactive OpenAPI documentation is automatically served at `/docs` and OpenAPI JSON at `/openapi.json` when running FastAPI.

| Method | Path | Success Code | Purpose |
| --- | --- | --- | --- |
| `GET` | `/health` | `200` | Liveness, DB connectivity check, active dialect (`postgresql` / `sqlite`), seeded model count, `(D-1) 23:00` contract |
| `GET` | `/models` | `200` | Registered forecasting models, hyperparameters, feature config, holdout MAE/RMSE benchmarks |
| `POST` | `/forecasts` | `201` / `200` | Generate & persist 24 hourly predictions, 80% intervals, explanations, and actuals; returns `200` with `deduplicated: true` when `idempotency_key` matches |
| `GET` | `/forecasts` | `200` | List persisted forecast runs filtered optionally by `target_date` and `model_key` |
| `GET` | `/forecasts/{forecast_id}` | `200` | Retrieve full forecast package, hourly bounds, reliability assessment, recommendations, and observed actuals |
| `GET` | `/forecasts/{forecast_id}/explanations` | `200` | Retrieve daily and peak-hour non-causal statistical factor attributions |
| `POST` | `/scenarios` | `201` | Persist a hypothetical capacity planning simulation (`demand_multiplier`, `fleet_capacity`) tied to a `forecast_id` |
| `GET` | `/scenarios/{scenario_id}` | `200` | Fetch a persisted hypothetical planning scenario |

### Error Status Codes
- **`422 Unprocessable Content`:** Unknown `model_key`, invalid Pydantic field ranges (`demand_multiplier <= 0` or `> 5`), or `LeakageError`.
- **`404 Not Found`:** Missing `forecast_id` or `scenario_id`.
- **`503 Service Unavailable`:** Database unreachable or uninitialized service state.

---

## 3. Running Locally

### Option A — Single-Process Development (Default)
When `MOBILITY_API_BASE_URL` is unset, Streamlit routes requests through an embedded FastAPI ASGI `TestClient` with full database migrations and persistence enabled:

```powershell
uv run streamlit run app/Home.py
```

### Option B — Multi-Service HTTP Mode (FastAPI + Streamlit)
Start the FastAPI backend cleanly on port `8000`:

```powershell
uv run python scripts/run_api.py
```

In a second terminal, point Streamlit to the running HTTP server:

```powershell
$env:MOBILITY_API_BASE_URL = "http://127.0.0.1:8000"
uv run streamlit run app/Home.py
```

---

## 4. Troubleshooting

| Symptom | Cause & Resolution |
| --- | --- |
| `Forecast API backend unavailable` in Streamlit | `MOBILITY_API_BASE_URL` points to an unreachable server. Start `uv run python scripts/run_api.py` or unset `MOBILITY_API_BASE_URL` for in-process ASGI mode. |
| `422` on `POST /forecasts` | `model_key` not in `model_versions` (`hist_gradient_boosting`, `seasonal_naive_weekly`, `classical_mstl_arima`) or leakage check triggered. |
| `Calibrator artifact SHA-256 mismatch` | `artifacts/evaluation/pretest_residual_calibrator.joblib` was modified or missing; restore verified artifact or re-run `uv run python scripts/run_evaluation.py`. |
