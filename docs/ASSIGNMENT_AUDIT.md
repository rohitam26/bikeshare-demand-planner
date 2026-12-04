# Assignment Audit

**Project:** Mobility Demand Modeling System — Explainable Time-Series Forecasting for Bike-Share Operations  
**Workspace:** `E:\develop\rap-ml-engineering-assignment`  
**Audit Date:** 2026-12-05  

## 1. Assignment Source Inspection

- Expected DOCX path: `docs/assignment/Bike Share Demand Planner.docx`
- Observed local state: `docs/assignment/` directory exists and is empty; `Bike Share Demand Planner.docx` is not present locally.
- Working specification: Authoritative requirements provided in the project directive (`PART 1` through `PART 21`).

## 2. Detailed Requirement Audit

| Area | Requirement Summary | Target Implementation | Target Files | Validation Method | Deliverable | Status |
|---|---|---|---|---|---|---|
| Environment & Git | Python 3.12 via `uv`, `main` + `rap-assignment` branch, `origin` remote check | `pyproject.toml`, `uv.lock`, `.github/workflows/ci.yml` | Root config files | `uv sync`, `git status`, `git remote -v` | Reproducible repo foundation | `IN_PROGRESS` |
| Data Ingestion | UCI Bike Sharing hourly data stored immutably in `data/raw/` | `scripts/download_data.py`, `data/loader.py` | `src/mobility_demand/data/` | Row count, date range, column check | Raw & validated dataset | `NOT_STARTED` |
| Data Validation & EDA | Check nulls, duplicates, continuity, outliers; plot seasonality & peaks | `scripts/validate_data.py`, `scripts/run_eda.py` | `reports/figures/`, `reports/` | Validation JSON + figure inspection | Validation report & EDA plots | `NOT_STARTED` |
| Leakage Prevention | Single origin before target day; 24h forecast; no target weather or same-day demand | `features/contract.py`, `features/builder.py` | `src/mobility_demand/features/` | Adversarial leakage unit tests | `docs/leakage_prevention.md` | `NOT_STARTED` |
| Model A (Baseline) | Same-hour-last-week (`t - 168h`) with fallback and rule-faithful explanation | `models/baseline.py` | `src/mobility_demand/models/` | Unit tests + 28-day backtest | Baseline predictions & metrics | `NOT_STARTED` |
| Model B (ML) | `HistGradientBoostingRegressor` with tuned lags, history length, complexity | `models/gradient_boosting.py` | `src/mobility_demand/models/` | Tuning & rolling backtest | Tuned ML artifacts | `NOT_STARTED` |
| Model C (Classical) | Classical time-series benchmark (SARIMA / justified classical model) | `models/classical_forecaster.py` | `src/mobility_demand/models/` | Forecast-origin & runtime check | Classical predictions & notes | `NOT_STARTED` |
| Tuning & Backtest | Tune >=3 settings pre-test; rolling 28-day evaluation under 10 min CPU | `scripts/run_tuning.py`, `scripts/run_evaluation.py` | `experiments/results/`, `reports/` | Chronological CV + timed CPU run | `reports/model_comparison.csv` | `NOT_STARTED` |
| Explainability | TreeSHAP / baseline explanations, daily + top-3 peaks, no raw vars | `explainability/*.py` | `src/mobility_demand/explainability/` | Reconciliation + text checks | `docs/explanation_method_writeup.md` | `NOT_STARTED` |
| Explanation Validation | Perturbation tests verifying direction & magnitude alignment | `explainability/validation.py` | `reports/explanation_validation.json` | `tests/explainability/` | Perturbation report & UI view | `NOT_STARTED` |
| Uncertainty & Ops | Pre-test residual intervals, holiday flags, aggregate recommendations | `uncertainty/`, `recommendations/` | `src/mobility_demand/` | Holiday & scope boundary tests | Reliability & advisor outputs | `NOT_STARTED` |
| Streamlit UI | Forecast Explorer, Model Comparison, Explanation Validation, Methodology | `app/Home.py`, `app/pages/` | `app/` | Headless app tests + manual check | Working interactive dashboard | `NOT_STARTED` |
| Submission Docs | README, methodology, limitations, demo script, checklist | `README.md`, `docs/*.md` | `docs/`, `README.md` | Command & path verification | Complete submission package | `IN_PROGRESS` |
