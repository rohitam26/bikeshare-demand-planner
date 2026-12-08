# Operational Readiness, Ethics & Production Governance

## 1. Runtime Performance & Compute Footprint
Verified on CPU (`Python 3.12.16`, Intel64, no GPU required):
- **28-Day End-to-End Evaluation Pipeline (`scripts/run_evaluation.py`):** **`234.97s` (`3.92 minutes`)** including per-model pre-test calibration across all 3 families and 28-day daily-refit evaluation, well below the `600s` (`10-minute`) operational constraint.
  - `hist_gradient_boosting` (28 daily fits + predictions): **`93.91s`** (`~3.35s/day` amortized).
  - `seasonal_naive_weekly`: **`1.54s`**.
  - `classical_mstl_arima` (`history_days=56`, daily MSTL+ARIMA refit): **`48.82s`**.
- **Single-Origin Production Inference (`forecast_origin = (D - 1) 23:00:00`):** Daily refit + 24-hour inference + TreeSHAP explanation completes in a few seconds, suitable for batch nightly cron execution before midnight staffing lock.
- **Memory & Storage:** Single-file tabular dataset (`~1.1 MB` raw CSV); rolling 365-day window is at most `8,760` rows, requiring negligible RAM (`< 500 MB`).

## 2. Latency, Failure Modes & Graceful Degradation
- **Strict Failure Mode Guards:**
  - `LeakageError` (`src/mobility_demand/features/contract.py`) blocks any attempt to pass post-origin history, missing required lag columns, or target-day observed columns (`temp`, `hum`, `windspeed`, `weathersit`, `casual`, `registered`, `cnt`).
  - Timestamp gaps (`165` observed historical gaps) are never imputed synthetically; lag features fall back cleanly to valid pre-origin observations (`t - 168h`, etc.).
- **Fallback Strategy:**
  - Primary model: `hist_gradient_boosting` (`TUNE-R5`, MAE `39.92`, holiday MAE `22.86`).
  - Deterministic fallback: `seasonal_naive_weekly` (`t - 168h`, MAE `62.88`, total 28-day wall time `1.54s`), zero fitting fragility.
- **Dashboard Separation (`app/Home.py`, `app/pages/`):** The Streamlit interface consumes precomputed evaluation artifacts (`artifacts/evaluation/`) and pre-fitted/cached origin predictors so interactive model switching and counterfactual inspection remain responsive without blocking on 28-day backtest loops.

## 3. Fairness, Bias & Privacy Audit
- **Demographic & PII Absence:** Inspected `data/raw/hour.csv` (`18` columns) and `reports/data_validation.json`. The dataset contains **zero personally identifiable information (PII)** and **zero protected demographic attributes** (no rider IDs, names, ages, genders, payment tokens, or origins/destinations). Counts are aggregated city-wide hourly totals (`casual`, `registered`, `cnt`).
- **Operational Equity Risk:** Because demand predictions are aggregate network-wide counts rather than station-level or neighborhood-level allocations, station redistribution teams should guard against allocating fleet strictly by historical ridership volume without auditing outer-neighborhood equity coverage.
- **Holiday & Weather Equity:** Sparse public holidays (`21` holidays in 2 years) and severe weather (`weathersit >= 3`, MAE `86.37` with `+81.94` overprediction bias) are surfaced via `"High Uncertainty"` flags so dispatchers do not over-commit outdoor crews during unsafe storms or misallocate holiday shifts.

## 4. Security & Supply-Chain Hygiene
- Audited `103` tracked files and `18` prior commits via `scripts/security_audit.py`: `0` secrets, `0` raw binaries/large artifacts tracked, `.gitignore` blocks `.env` and `data/raw/*`.
- CI workflow (`.github/workflows/ci.yml`) runs automated `ruff check`, `ruff format --check`, and `pytest` with least-privilege `permissions: contents: read`.
- License (`LICENSE`): MIT.
