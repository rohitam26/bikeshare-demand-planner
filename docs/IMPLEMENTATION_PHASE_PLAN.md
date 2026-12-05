# Implementation Phase Plan (Post-Phase-0 Minimal Roadmap)

This roadmap defines the exact, strictly scoped phases following the Phase 0 Architecture & Baseline Freeze. No phase may alter the frozen forecasting models (`SeasonalNaiveBaseline`, `HistGBRForecaster TUNE-C4`, `ClassicalMSTLArimaForecaster`), alter the 28-day holdout dates (`2012-12-04`–`2012-12-31`), fabricate weather/station metrics, or add excluded infrastructure (Snowflake, dbt, Kafka, Kubernetes, Redis, or unrequested S3).

---

## Overview of Phases

| Phase | Scope & Objective | Core Deliverables | Exit Gate Criteria |
| --- | --- | --- | --- |
| **Phase 0 *(Current — Audit Only)*** | Complete audit, independent numerical reproduction, leakage/explainability/scope freeze, minimal target architecture | 9 Phase 0 markdown docs + architecture diagrams (`docs/`) | Frozen artifacts unchanged (exact SHA-256); 0 source/branch mutations; approved by user |
| **Phase 1 *(Already Implemented on `feat/phase1-supabase-fastapi`)*** | Supabase PostgreSQL SQL migrations + SQLAlchemy repo + FastAPI REST API + Streamlit API client | `supabase/migrations/0001..0003.sql`, `src/mobility_demand/{db,api}/`, `app/components/api_client.py`, `8` DB/API tests | Verified (`38` pytest pass locally; live Supabase `BLOCKED BY CREDENTIALS` until `SUPABASE_DB_URL` supplied) |
| **Phase 2 — API Fidelity & Trust-Page Completion (`Phase 1B` Remediation)** | Fix exact audit findings `EX-01` and `EX-02` cleanly so all 3 Streamlit views operate strictly via FastAPI with 100% numeric parity | 1. Additive migration `0004_explanation_baselines.sql` + ORM/repo update storing `model_expected_daily_baseline` & peak `comparable_reference_demand`<br/>2. FastAPI `POST /forecasts/{id}/perturbations` endpoint<br/>3. Refactor `app/pages/02_Explanation_and_Trust.py` to remove in-UI `HistGBRForecaster` fitting<br/>4. Parity unit test checking live domain vs DB-reloaded API payload (`< 1e-4` diff) | Full `pytest` pass, `ruff` clean, zero in-UI ML training remaining |
| **Phase 3 — Live Supabase Verification & Local Container Packaging *(Optional / Credential-Gated)*** | Execute real Postgres migration push if `SUPABASE_DB_URL` is provided; optionally add single-repo `Dockerfile` / `docker-compose.yml` (FastAPI + Streamlit + Postgres) only if deployment packaging is requested | Live Postgres test report (`VERIFIED` or `BLOCKED BY CREDENTIALS` maintained honestly); minimal compose stack (no Redis/Kafka/Snowflake/dbt) | Zero fake cloud claims; `security_audit.py` clean |
| **Phase 4 — Documentation Reconciliation, Visual/UI Polish & Submission Closure** | Align `README.md`, `docs/SYSTEM_DESIGN.md`, `docs/demo_script.md` (`199.46s` / `302.11s` actuals, 3 pages, API endpoints), regenerate UI screenshots if dashboard text changed, and integrate user's 3–5 min demo video link | Clean synced docs, final PR checks on GitHub Actions CI, verified end-to-end checklist | GitHub CI green, all freeze hashes unchanged, ready for final grading |

---

## Non-Negotiable Execution Rules for Phases 2–4

1. Every phase executes on a feature branch off latest `main` (never pushing or force-rewriting directly on `main`).
2. Before merging any phase, re-verify SHA-256 digests of `data/raw/hour.csv`, `artifacts/evaluation/*`, `reports/model_comparison.csv`, `reports/evaluation_summary.json`, `reports/explanation_validation.json`, and `experiments/results/tuning_summary.json`.
3. Never commit `.env` or secret credentials; verify via `uv run python scripts/security_audit.py`.
4. Stop cleanly if waiting on external credentials (`SUPABASE_DB_URL`) or user deliverables (demo video recording / `Bike Share Demand Planner.docx`), marking status honestly rather than simulating success.
