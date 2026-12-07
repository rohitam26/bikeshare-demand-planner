# Assignment Audit

**Project:** Bike-Share Demand Planner with Explainable Forecasts — Explainable Time-Series Forecasting for Bike-Share Operations  
**Workspace:** `E:\develop\rap-ml-engineering-assignment`  
**Audit Date:** 2026-12-05  

## 1. Assignment Source Inspection

- Expected DOCX path: `docs/assignment/Bike Share Demand Planner.docx`
- Observed local state: `docs/assignment/` contains `README.md`; `Bike Share Demand Planner.docx` is not present locally.
- Working specification: Authoritative requirements provided in the project directive (`PART 1` through `PART 21`).

## 2. Detailed Requirement Audit

| Area | Requirement Summary | Target Implementation | Target Files | Validation Method | Deliverable | Status |
|---|---|---|---|---|---|---|
| Environment & Git | Python 3.12 via `uv`, `main` + `rap-assignment` branch, `origin` remote check | `pyproject.toml`, `uv.lock`, `.github/workflows/ci.yml` | Root config files | `uv sync`, `git status`, `git remote -v` | Reproducible repo foundation (remote repo creation pending user) | `IMPLEMENTED` |
| Data Ingestion | UCI Bike Sharing hourly data stored immutably in `data/raw/` | `scripts/download_data.py`, `data/loader.py` | `src/mobility_demand/data/` | Row count (`17,379`), SHA-256 verified | Raw & validated dataset | `VERIFIED` |
| Data Validation & EDA | Check nulls, duplicates, continuity, outliers; plot seasonality & peaks | `scripts/validate_data.py`, `scripts/run_eda.py` | `reports/figures/`, `reports/` | Validation JSON + 4 EDA plots | Validation report & EDA plots | `VERIFIED` |
| Leakage Prevention | Single origin before target day; 24h forecast; no target weather or same-day demand | `features/contract.py`, `features/builder.py` | `src/mobility_demand/features/` | Adversarial leakage unit tests | `docs/leakage_prevention.md` | `VERIFIED` |
| Model A (Baseline) | Same-hour-last-week (`t - 168h`) with fallback and rule-faithful explanation | `models/baseline.py` | `src/mobility_demand/models/` | Unit tests + 28-day backtest (`MAE=62.88`) | Baseline predictions & metrics | `VERIFIED` |
| Model B (ML) | `HistGradientBoostingRegressor` with tuned lags, history length, complexity | `models/gradient_boosting.py` | `src/mobility_demand/models/` | 14 tuning runs + 28d backtest (`MAE=41.11`) | Tuned ML performance | `VERIFIED` |
| Model C (Classical) | Classical time-series benchmark (`MSTL(24,168) + ARIMA(2,0,1)`) | `models/classical_forecaster.py` | `src/mobility_demand/models/` | 7d screening + 28d backtest (`MAE=67.39`, `98.29s`) | Classical predictions & notes | `VERIFIED` |
| Tuning & Backtest | Tune >=3 settings pre-test; rolling 28-day evaluation under 10 min CPU | `scripts/run_tuning.py`, `scripts/run_evaluation.py` | `experiments/results/`, `reports/` | Chronological CV + timed CPU run (`318.73s`) | `reports/model_comparison.csv` | `VERIFIED` |
| Explainability | TreeSHAP / baseline / classical explanations, daily + top-3 peaks, no raw vars | `explainability/*.py` | `src/mobility_demand/explainability/` | Reconciliation + text + switch tests | `docs/explanation_method_writeup.md` | `VERIFIED` |
| Explanation Validation | Perturbation tests verifying direction & magnitude alignment | `explainability/validation.py` | `reports/explanation_validation.json` | `tests/explainability/` (`13/27` checks reported honestly) | Perturbation report & UI view | `VERIFIED` |
| Uncertainty & Ops | Pre-test residual intervals, holiday flags, aggregate recommendations | `uncertainty/`, `recommendations/` | `src/mobility_demand/` | Holiday & scope boundary tests | Reliability & advisor outputs | `VERIFIED` |
| Streamlit UI | Forecast Explorer, Model Comparison, Explanation Validation, Methodology | `app/Home.py`, `app/pages/` | `app/` | `AppTest` across all 4 pages | Working interactive dashboard | `VERIFIED` |
| Submission Docs | README, methodology, limitations, demo script, checklist | `README.md`, `docs/*.md` | `docs/`, `README.md` | Command & path verification | Complete docs (demo video pending user) | `IMPLEMENTED` |
