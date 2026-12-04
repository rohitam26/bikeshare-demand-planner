# Technical Decisions Log

This document records significant engineering and modeling decisions, alternatives considered, rationale, evidence, and trade-offs.

---

## TD-01: Python 3.12 via `uv` and `pyproject.toml`

- **Decision:** Target Python `3.12.16` managed with `uv` (`pyproject.toml` + `uv.lock`).
- **Alternatives considered:** System Python `3.14.6` with `pip`; `conda`.
- **Reason for choice:** Core ML/explainability libraries (`shap`, `statsmodels`, `scikit-learn`, `numpy`) have mature prebuilt wheels on Python 3.12, whereas Python 3.14 can fail on C-extension builds (`numba`/`shap`/`statsmodels`). `uv` provides fast, deterministic lockfile resolution.
- **Evidence:** `uv python list --only-installed` confirmed `cpython-3.12.16` locally; `uv sync --dev` resolution verifies all dependencies cleanly.
- **Trade-offs:** Requires Python 3.12 runtime in local/CI environments (captured via `.python-version` and CI setup).
- **Consequences:** Reliable cross-environment reproducibility on Windows and Linux CI runners.

## TD-02: Exclusion of Target-Day Observed Weather from Primary Forecast Features

- **Decision:** Exclude target-day observed `temp`, `atemp`, `hum`, `windspeed`, and `weathersit` from primary operational forecasting features.
- **Alternatives considered:** (a) Use historical observed target-day weather directly; (b) fabricate synthetic forecasts with noise.
- **Reason for choice:** The UCI dataset records *observed* weather, not day-ahead weather forecasts. Using target-day observed weather leaks future information unavailable to a bike-share operator at yesterday's forecast origin, inflating accuracy unrealistically.
- **Evidence:** Assignment forecast-origin specification (Part 5.2).
- **Trade-offs:** Higher MAE/RMSE on days with sudden weather shocks compared to an oracle weather model.
- **Consequences:** Evaluation reflects genuine operational accuracy; future integration of an archived NWP weather forecast feed can cleanly extend the feature contract without altering core architecture.

## TD-03: No LLMs, Databases, or Distributed Infrastructure

- **Decision:** Use local deterministic Python modules, Parquet/CSV/JSON artifacts, and Streamlit without external LLM APIs or databases.
- **Alternatives considered:** LLM-generated explanations; PostgreSQL/MLflow servers.
- **Reason for choice:** Natural-language explanations generated via deterministic templates backed by TreeSHAP/baseline attribution evidence guarantee **model fidelity**, zero hallucination, zero API cost, and deterministic testability. Local artifact files keep setup reproducible for reviewers.
- **Evidence:** Assignment Part 3 & Part 10 requirements.
- **Trade-offs:** Template-based prose is less varied than free-form LLM text, in exchange for exact numeric reconciliation and zero hallucination risk.
- **Consequences:** Fast offline execution and 100% deterministic explanation verification.
