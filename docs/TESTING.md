# Testing & Verification Guide

## 1. Automated Verification Commands

```powershell
# Lint & format verification
uv run ruff check .
uv run ruff format --check .

# Full pytest suite (unit, leakage, explainability, rolling evaluation, Streamlit AppTest)
uv run pytest
```

## 2. Test Coverage Summary (`30 passed`)

| Test Suite | File | Scope & Verified Behaviors |
|---|---|---|
| Config | `tests/unit/test_config.py` | Package version, default paths, 28-day holdout & random seed |
| Data & Validation | `tests/unit/test_data_validation.py` | Schema checks, datetime parsing, duplicate/gap/negative/category detection |
| Feature Engineering | `tests/unit/test_features.py` | Chronological 28-day split, UCI calendar/holiday encoding, timestamp-indexed lag lookup across missing hours, exact equivalence of `build_training_dataset` and `build_features` |
| Adversarial Leakage | `tests/leakage/test_leakage_prevention.py` | Rejects post-origin history rows (`LeakageError`), rejects lags `< 24h`, rejects target timestamps `<= origin`, verifies exclusion of target weather (`temp`, `hum`, `windspeed`, `weathersit`), verifies target-day demand mutation invariance across all 3 models & year-boundary (`2012->2013`) |
| Forecasting Models | `tests/unit/test_models.py` | Exact `t-168h` baseline + gap fallback, deterministic `HistGBRForecaster` reproducibility, `ClassicalMSTLArimaForecaster` origin guard |
| Rolling Evaluation | `tests/unit/test_evaluation_and_rolling.py` | MAE/RMSE math, 24 predictions/day across 28 days (`672` rows), segmented evaluation |
| Explainability & Uncertainty | `tests/explainability/test_explainability_and_uncertainty.py` | Model-switch explanation updates, TreeSHAP reconciliation (`< 1e-2`), raw variable jargon guard, perturbation checks, Christmas Day holiday uncertainty warning, out-of-sample coverage evaluation, aggregate recommendation scope |
| App & Service | `tests/app/test_app_integration.py`, `tests/app/test_streamlit_pages.py` | Multi-model switching in `prediction_service`, future date (`2013-01-01`) handling without fabricated actuals, live `AppTest` execution across `Home.py`, `01_Model_Laboratory.py`, and `02_Explanation_and_Trust.py` |

## 3. Skipped Tests

None (`0` skipped, `30` passed). On clean CI runners without `data/raw/hour.csv`, `tests/app/test_streamlit_pages.py` automatically verifies graceful empty-state error handling instead of failing on missing raw data.
