# Final Verification Report (Phase 2 Submission Gate)

**Verification Date:** 2026-12-05  
**Branch:** `feat/phase1-supabase-fastapi`  
**Environment:** Python `3.12.16` via `uv`, Windows host (`CPU-only`; no Docker daemon, no `psql`/`supabase` CLI, no `SUPABASE_DB_URL` credentials).

---

## 1. Automated QA & Security Verification Summary

| Check Command | Scope | Measured Outcome | Status |
| --- | --- | --- | --- |
| `uv run pytest -v` | Unit, Data, Features, Models, Evaluation, Leakage (`6`), XAI (`4`), DB (`4`), API (`8`), App (`4`) | **`42 passed, 0 failed, 0 skipped`** (`76.95s` / re-verified post final doc edits) | `VERIFIED` |
| `uv run ruff check .` | Lint rules `E, F, I, W, UP, B` across `src, app, scripts, tests` | `All checks passed!` (`0` errors) | `VERIFIED` |
| `uv run ruff format --check .` | Code formatting consistency | `0` unformatted files | `VERIFIED` |
| `uv pip check` | Dependency graph integrity (`pyproject.toml` / `uv.lock`) | `Checked 77 packages ... All installed packages are compatible` | `VERIFIED` |
| `uv run python scripts/validate_data.py` | Full UCI `hour.csv` schema, types, nulls, duplicates, gaps | `passed: true` (`17,379` rows, `165` documented gaps) | `VERIFIED` |
| `uv run python scripts/security_audit.py` | All tracked files & full Git commit history secret + hygiene scan | `SECURITY AUDIT PASSED` (`0` secrets or forbidden files) | `VERIFIED` |
| In-memory 28-day Baseline Reproduction | Pre-test calibrator + all 3 models across `2012-12-04..2012-12-31` | **`max_pred_diff = 0.000000`** across all `2,016` slots (`302.11s` CPU `< 600s`; frozen `199.46s`) | `VERIFIED` |

---

## 2. Frozen Artifact SHA-256 Integrity Ledger

| Artifact Path | Expected & Observed SHA-256 Digest | Immutable? |
| --- | --- | --- |
| `data/raw/hour.csv` | `E03DE4EE4EF4DC376AC6E04BF829673C6269E8EBA5C60FA121640FA2F829504F` | **Yes (Exact Match)** |
| `artifacts/evaluation/test_predictions_28d.parquet` | `CF8718DEBF38E83148B36D5006BC05DDF0D6908CE176C4BEC0697F8D1A01682F` | **Yes (Exact Match)** |
| `artifacts/evaluation/pretest_residual_calibrator.joblib` | `205489D6B3036E56E33E9F79CB14E29F51B1BD5362947D658F86358CF746C645` | **Yes (Exact Match)** |
| `reports/model_comparison.csv` | `5E4078ADE4B9587560A8294BFCB35371D83C5C48E7280E2139E5423603E5E87C` | **Yes (Exact Match)** |
| `reports/evaluation_summary.json` | `CC23C20223E24583FE3749DF5B3CF67373DC57C1948E4470A92E6564E2AC252E` | **Yes (Exact Match)** |
| `reports/explanation_validation.json` | `4F55A98F3293D3B0E4218200BB38F270C3DB25473750AB6911F0F11580A80E6F` | **Yes (Exact Match)** |
| `experiments/results/tuning_summary.json` | `DF1AA618AAB4C7A976239FCB5A7B47DC25B9CE6D5AD34BFAC45F6AA643A99363` | **Yes (Exact Match)** |

---

## 3. Specific Integration & Remediation Gates

- **`EX-01` Explanation Persistence Parity:** Verified by `test_ex01_explanation_persistence_parity` and `test_sqlite_existing_database_upgrades_add_ex01_columns`. DB reload preserves `model_expected_daily_baseline`, `comparable_reference_total`, Peak #1/#2/#3 order, and exact `comparable_reference_demand` without deriving references from SHAP subtraction.
- **`EX-02` Perturbation API:** Verified by `test_ex02_perturbations_across_all_models_and_leakage_guards` (`hist_gradient_boosting`, `seasonal_naive_weekly`, `classical_mstl_arima`, plus HTTP `422` on `temp`/`hum`/`weathersit`/`cnt`/`actual_demand`). `03_Explanation_and_Trust.py` uses zero direct ML fitting.
- **Database Status:** `LOCALLY TESTED` via SQLite + SQLAlchemy + ordered migration `0001..0004` structure checks; `BLOCKED BY CREDENTIALS` for live Supabase Cloud Postgres (`SUPABASE_DB_URL` unset).
- **Docker Status:** `Dockerfile` and `docker-compose.yml` syntax/healthcheck verified via `test_docker_and_compose_configuration_valid`; live `docker build` / `docker compose up` not run because Docker Engine is not installed locally.
- **Screenshots & Video Status:** Earlier captures `reports/screenshots/01..03*.png` exist; live Chrome DevTools captures for views `04..06` failed due to inactive Chrome remote debugging (`DevToolsActivePort` missing). Live demo video recording (`demo/video_link.md`) awaits user capture.
