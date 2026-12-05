# Final Frozen System Architecture (Minimal Assignment-Aligned Design)

**Project:** Bike-Share Demand Planner with Explainable Forecasts (`Mobility Demand Modeling System`)  
**Freeze Date:** 2026-12-05  
**Design Principle:** Preserve 100% of the verified forecasting engine and keep infrastructure **strictly proportional** to the assignment requirements—retaining a clean 3-tier architecture (Streamlit UI -> FastAPI Backend -> Forecasting Domain + PostgreSQL/SQLite Persistence) while excluding unnecessary distributed or warehouse infrastructure.

---

## 1. Component Evaluation & Architectural Freeze Decisions

| Layer / Candidate Technology | Audited Status | Freeze Decision | Justification |
| --- | --- | --- | --- |
| **Forecasting Engine** (`data/`, `features/`, `models/`, `forecasting/`, `evaluation/`, `uncertainty/`) | `VERIFIED` (Bit-exact `0.000000` diff reproduction) | **FREEZE & RETAIN UNCHANGED** | Enforces `(D-1) 23:00` single origin, excludes target weather, delivers `41.1099` MAE & `86.42%` holdout coverage in `199.46s`–`302.11s` CPU. |
| **Explainability Layer** (`explainability/`) | `VERIFIED` Core (`TreeSHAP`, Baseline lookup, `MSTL`, NL, Perturbation validator) | **RETAIN + FIX MINOR HYDRATION BUG (`EX-01`)** | Faithful per-model explanations, zero jargon leakage, honest 4-way perturbation audit (`14 PASS, 8 FAIL, 1 INC, 4 INVALID`). |
| **Operational Advisor & Planning Service** (`recommendations/operator_advisor.py`, `/scenarios`) | `VERIFIED` | **RETAIN** | Strictly scoped to aggregate hourly network guidance + `is_hypothetical = TRUE` scenario stress tests. |
| **FastAPI Backend** (`src/mobility_demand/api/`) | `LOCALLY TESTED` (`8` endpoints, `TestClient` parity) | **RETAIN + ADD PERTURBATION ROUTE (`EX-02`)** | Centralizes model execution, SHA-256 calibrator validation, idempotency, and `LeakageError -> 422` enforcement. Add `POST /forecasts/{id}/perturbations` and fix baseline reference persistence (`EX-01`). |
| **PostgreSQL / Supabase Persistence** (`supabase/migrations/`, `src/mobility_demand/db/`) | `LOCALLY TESTED` (SQLite fallback) / `BLOCKED BY CREDENTIALS` (Supabase Cloud) | **RETAIN AS OPTIONAL REMOTE / SQLITE DEFAULT** | Additive SQL migrations + `ForecastRepository` give clean operational auditability with zero local setup friction via SQLite fallback. |
| **Streamlit Frontend** (`app/Home.py`, `app/pages/01..02`, `app/components/`) | `LOCALLY TESTED` (`4` `AppTest` checks) | **RETAIN + REMOVE DIRECT MODEL REFIT ON TRUST PAGE** | Consumes FastAPI via `MobilityAPIClient` (HTTP or in-process ASGI); route Trust page perturbation slider through FastAPI so UI holds zero ML training logic. |
| **AWS S3 Artifact Store** | Not implemented (`boto3` not installed) | **DO NOT ADD BY DEFAULT (DEFERRED)** | Dataset is immutable UCI `hour.csv` (`~1.1 MB`) + serialized evaluation artifacts `< 40 KB`. S3 adds credential/IAM friction with zero assignment gain unless multi-container stateless deployment requires external object storage later. |
| **Snowflake / dbt / Kafka / Kubernetes / Redis / Airflow / MLflow** | Not implemented | **EXPLICITLY EXCLUDED** | Single-city hourly batch demand (`17,379` rows, `< 5 min` CPU run) has zero analytical warehouse, streaming, distributed cache, or orchestrator justification. Experiment tracking is already versioned reproducibly in Git (`experiments/results/`, `reports/`). |

---

## 2. Frozen Minimal Architecture Diagram

```mermaid
flowchart LR
    User["Bike-Share Operator / Reviewer"] -->|"Browser UI"| UI["Streamlit App<br/>(app/Home.py, pages/01..02)"]

    subgraph Backend["Application & API Layer (src/mobility_demand/api/)"]
        Client["MobilityAPIClient<br/>(HTTP or In-Process ASGI)"] --> FastAPI["FastAPI Routes<br/>/health /models /forecasts /explanations /scenarios /perturbations"]
        FastAPI --> Service["MobilityForecastService"]
    end

    UI --> Client

    subgraph Domain["Frozen Core ML Engine (src/mobility_demand/)"]
        Origin["Forecast Origin Guard<br/>features/contract.py ((D-1) 23:00)"] --> Feat["Gap-Safe Feature Builder<br/>features/builder.py + calendar.py"]
        Feat --> Models["BaseForecaster Family<br/>HistGBR (TUNE-C4) | SeasonalNaive | MSTL+ARIMA"]
        Models --> XAI["Explainability Engine<br/>TreeSHAP | Lookup | MSTL + NL"]
        Models --> Unc["ResidualCalibrator<br/>Pre-test 80% Bands + Holiday Alerts"]
        XAI --> Adv["Operator Advisor<br/>Aggregate Staging Windows"]
    end

    Service --> Domain

    subgraph Persistence["Storage & Frozen Artifacts"]
        Service --> Repo["ForecastRepository (db/repository.py)"]
        Repo --> DB["PostgreSQL (Supabase via SUPABASE_DB_URL)<br/>or Local SQLite Fallback"]
        Service --> Frozen["Frozen Read-Only Artifacts<br/>data/raw/hour.csv | artifacts/evaluation/ | reports/"]
    end
```

---

## 3. End-to-End Request & Temporal Isolation Sequence

```mermaid
sequenceDiagram
    autonumber
    actor Operator
    participant UI as Streamlit UI
    participant API as FastAPI Service
    participant Domain as Core Forecasting + XAI
    participant DB as Postgres / SQLite

    Operator->>UI: Select target_date D & model_key
    UI->>API: POST /forecasts {target_date: D, model_key}
    API->>DB: Lookup idempotency_key (D:model_key)
    alt Cached Run Found
        DB-->>API: Return persisted ForecastRun + Hourly + Explanations
    else New Forecast Request
        API->>Domain: Verify pretest_residual_calibrator.joblib SHA-256
        API->>Domain: Slice history <= (D - 1) 23:00:00 (contract.py)
        Domain->>Domain: Fit & predict 24h (zero target-day weather)
        Domain->>Domain: Compute TreeSHAP / Lookup / MSTL + 80% intervals + Advisor
        Domain-->>API: Return DayForecastPackage
        API->>DB: Persist run, 24 hourly rows, explanations & baselines atomically
    end
    API-->>UI: ForecastDetailResponse (JSON)
    UI-->>Operator: Chart, Top-3 Peaks, Reliability Banner, Advice, Scenario Planner
```
