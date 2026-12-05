# Explainability Persistence Specification (EX-01 Remediation)

**Audit Finding Remediated:** `EX-01`  
**Affected Layers:** PostgreSQL Schema (`supabase/migrations/`), SQLAlchemy ORM (`src/mobility_demand/db/`), FastAPI Schemas & Service (`src/mobility_demand/api/`), Streamlit Client Hydration (`app/components/api_client.py`).

---

## 1. Root Cause of Original `EX-01` Issue

Previously, `forecast_runs` persisted `predicted_daily_total` and `comparable_reference_total`, while `forecast_explanations` omitted peak-hour comparable references (`comparable_reference_demand`) and `model_expected_daily_baseline` (`24 * phi_0`). Consequently, reloading an explanation via `GET /forecasts/{id}` or `GET /forecasts/{id}/explanations` fell back to subtracting top-3 TreeSHAP contributions from `predicted_demand`:

$$\text{approx\_ref} = \hat{y}_{\text{peak}} - \sum_{g \in \text{top-3}} \phi_g$$

Because TreeSHAP contributions measure shifts relative to the **model training average expectation** ($\phi_0 \approx 189$) rather than the **trailing 56-day comparable-day historical benchmark**, subtracting TreeSHAP values corrupted `comparable_reference_demand` and lost Peak #1/#2/#3 ordering on DB reload.

---

## 2. Additive Remediation Design

1. **Migration [`supabase/migrations/202612050004_explanation_baselines.sql`](../supabase/migrations/202612050004_explanation_baselines.sql):**
   - `forecast_runs`: adds `model_expected_daily_baseline DOUBLE PRECISION`, `difference_from_reference DOUBLE PRECISION`, and `reliability_reasons_json JSONB`.
   - `forecast_explanations`: adds `peak_rank SMALLINT`, `peak_predicted_demand DOUBLE PRECISION`, `comparable_reference_demand DOUBLE PRECISION`, and `difference_from_reference DOUBLE PRECISION`.
2. **Existing SQLite Upgrades (`src/mobility_demand/db/migrate.py`):**
   - `_upgrade_sqlite_schema` inspects `PRAGMA table_info(...)` and idempotently executes `ALTER TABLE ... ADD COLUMN` when upgrading legacy SQLite files created before `0004`.
3. **Direct Hydration (`_hydrate_explanations` in `src/mobility_demand/api/service.py`):**
   - Reads `model_expected_daily_baseline`, `difference_from_reference`, `peak_predicted_demand`, `comparable_reference_demand`, and peak rank directly from persisted database columns.
   - **Never derives comparable historical demand by subtracting SHAP attributions.**

---

## 3. Parity Verification Evidence

Verified automatically in `tests/unit/test_api.py::test_ex01_explanation_persistence_parity` and `tests/unit/test_db_migrations_and_repo.py::test_sqlite_existing_database_upgrades_add_ex01_columns`:
- Reloaded `GET /forecasts/{id}/explanations` and hydrated `DayForecastPackage` match `create_forecast_package_for_day` (`abs < 1e-4`) on daily total, comparable historical baseline, difference, TreeSHAP expected daily baseline (`24 * phi_0`), Peak #1/#2/#3 ordering, and every peak hour's predicted demand, comparable reference, and delta.
