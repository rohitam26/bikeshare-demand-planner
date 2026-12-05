# Consolidated Technical Decision Log (Phase 0 Freeze)

This log consolidates historical decisions (`TD-01`–`TD-04`) with Phase 0 audit resolutions (`TD-05`–`TD-11`) governing baseline preservation, minimal system architecture, explainability fidelity, and honest verification rules.

---

## Core Data, Model & Leakage Decisions (Historical -> Frozen)

- **TD-01 — Python 3.12 via `uv` (`pyproject.toml` + `uv.lock`):**  
  *Frozen.* Provides deterministic binary wheel support for `shap`, `statsmodels`, `scikit-learn`, `numpy`, and `fastapi` across Windows and Ubuntu CI (`77` packages compatible via `uv pip check`).
- **TD-02 — Exclusion of Target-Day Observed Weather (`FORBIDDEN_TARGET_OBSERVED_COLUMNS`):**  
  *Frozen.* UCI `temp`, `atemp`, `hum`, `windspeed`, and `weathersit` are realized target-day observations, not archived NWP forecasts. Never feed them into forecast-time features or fake NWP weather inputs (`LeakageError` enforced).
- **TD-03 *(Superseded by TD-05)* — Earlier Standalone Streamlit Architecture:**  
  *Historical context.* Initially (`TD-03`), the app ran without a database or API layer. Phase 1 introduced a thin `FastAPI` + `PostgreSQL/SQLite` persistence layer while **retaining deterministic Python/SHAP templates (zero LLM hallucinations)** cleanly via `MobilityAPIClient`.
- **TD-04 — Classical Benchmark `ClassicalMSTLArimaForecaster` (`MSTL(24, 168) + ARIMA(2,0,1)`):**  
  *Frozen.* Chosen over single-period `SARIMA(..., 24)` (`~420s` projected, converges poorly) and harmonic `ARIMAX` (`~180s` projected) based on 7-day validation evidence (`52.75s`–`65.65s` on full 28d rolling refit, captures dual 24h + 168h seasonality within CPU budget).

---

## Architecture & Scope Decisions (Phase 0 Freeze)

- **TD-05 — Minimal 3-Tier Backend (`FastAPI` + `PostgreSQL / SQLite Fallback`):**  
  Retain `src/mobility_demand/api/` + `src/mobility_demand/db/` + `supabase/migrations/` as the single operational execution and audit boundary. Streamlit consumes FastAPI via `MobilityAPIClient` (HTTP when `MOBILITY_API_BASE_URL` is configured, else seamless in-process ASGI `TestClient` with SQLite fallback for frictionless grading/CI).
- **TD-06 — Explicit Exclusion of Snowflake, dbt, Kafka, Kubernetes, Redis, and MLflow Servers:**  
  *Frozen Rejection.* The assignment processes `17,379` rows (`< 2 MB`) on single-node CPU (`199s`–`302s` total eval). Adding cloud warehouses, streaming brokers, container orchestrators, or Redis adds zero functional benefit to the assignment rubric and violates the minimal architecture freeze. Experiment history lives deterministically in `experiments/results/` and `reports/`.
- **TD-07 — AWS S3 Deferred / Not Added to Baseline Assignment:**  
  Evaluated during Phase 0: UCI `hour.csv` (`~1.1 MB`) and serialized evaluation artifacts (`test_predictions_28d.parquet` `35.4 KB`, `pretest_residual_calibrator.joblib` `1.0 KB`) are already portable, checksummed, and reproducible without S3 IAM dependencies. S3 is deferred unless explicitly required for multi-node cloud deployment later.

---

## Explainability, Operational Planning & QA Governance Decisions

- **TD-08 — Strict Model-Specific Explainability Dispatch (No Synthetic SHAP on Baseline/Classical):**  
  `HistGBRForecaster` uses exact `TreeSHAP` grouped into 5 jargon-free domain concepts (`reconciliation < 1e-2`); `SeasonalNaiveBaseline` cites exact `t - 168h` lookup timestamps/fallbacks; `ClassicalMSTLArimaForecaster` decomposes exact `MSTL(24,168) + ARIMA` components.
- **TD-09 — Honest Four-Way Perturbation Reporting (`14 PASS, 8 FAIL, 1 INCONCLUSIVE, 4 INVALID_TEST`):**  
  Do not tune away or suppress the `8` failing regime-scale sensitivity checks on `HistGBRForecaster` (`trailing 7d uplift` & `multi-week uplift`). Keep history-consistent `build_features` probes and document the mathematical distinction between local TreeSHAP additivity and non-monotonic global tree step functions honestly.
- **TD-10 — Strict Aggregate Network Scope + Explicit Hypothetical Tagging on `/scenarios`:**  
  Reject any feature claiming station inventory, OD flows, GPS telemetry, battery SoC, or repair history. Every capacity planning scenario persists `is_hypothetical = TRUE` (Pydantic + SQL `CHECK`) and renders explicit stress-test disclaimers.
- **TD-11 — Remediation Items Locked for Next Code Pass (`EX-01` & `EX-02`):**  
  Before considering the platform polish complete:
  1. Persist exact `model_expected_daily_baseline` and peak `comparable_reference_demand` in DB/API so DB reloads preserve exact values (`EX-01`).
  2. Route `app/pages/02_Explanation_and_Trust.py`'s interactive perturbation slider through a dedicated FastAPI endpoint instead of refitting `HistGBRForecaster` inside Streamlit (`EX-02`).
  3. Reconcile legacy runtime/test-count figures in `docs/demo_script.md`, `README.md`, and `docs/SYSTEM_DESIGN.md` after final verification, and note pending user actions (`Demo Video`, optional `Bike Share Demand Planner.docx`, optional live `SUPABASE_DB_URL`).
