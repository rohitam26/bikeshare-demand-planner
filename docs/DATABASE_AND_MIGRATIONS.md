# PostgreSQL / Supabase Database & Migrations Guide

This document covers the operational persistence layer implemented under `supabase/migrations/` and `src/mobility_demand/db/`.

---

## 1. Purpose & Security Boundary

- **Operational Store (`7` Tables):** `datasets`, `model_versions`, `forecast_runs`, `hourly_predictions`, `forecast_explanations`, `planning_scenarios`, and `actual_observations`.
- **Least-Privilege Architecture:** Only the FastAPI backend connects to PostgreSQL via `SUPABASE_DB_URL` or `MOBILITY_DATABASE_URL`. Streamlit talks exclusively to FastAPI and never stores database credentials or service-role keys.
- **SQLite Development Fallback:** When no PostgreSQL connection string is set, `resolve_database_url()` defaults cleanly to `sqlite:///artifacts/local_mobility_dev.db` so tests and local reviews run without cloud credentials.

---

## 2. Ordered SQL Migrations

| Order | File | Responsibility | Status |
|---:|---|---|---|
| 1 | `supabase/migrations/202612050001_initial_schema.sql` | 7 relational tables, PK/FK keys, `CHECK` constraints (`is_hypothetical = TRUE`, `upper_80 >= lower_80`), `UNIQUE` keys, composite indexes, and `set_updated_at()` triggers | `LOCALLY TESTED` (structure/SQLite parity); `BLOCKED BY CREDENTIALS` on Supabase Cloud |
| 2 | `supabase/migrations/202612050002_rls_and_policies.sql` | Enables RLS across all 7 tables; guards `pg_roles` checks cleanly for `authenticated` read-only and `service_role` full access | `LOCALLY TESTED` (syntax/role guards); `BLOCKED BY CREDENTIALS` on Supabase Cloud |
| 3 | `supabase/migrations/202612050003_seed_reference_models.sql` | Idempotent `ON CONFLICT DO NOTHING` seed for UCI dataset (`sha256=e03de4...`) and the 3 benchmark models | `LOCALLY TESTED` via `ForecastRepository` |
| 4 | `supabase/migrations/202612050004_explanation_baselines.sql` | Additive `EX-01` upgrade adding `model_expected_daily_baseline`, `difference_from_reference`, `reliability_reasons_json`, `peak_rank`, `peak_predicted_demand`, `comparable_reference_demand` | `LOCALLY TESTED` (Postgres SQL + SQLite `_upgrade_sqlite_schema`) |

---

## 3. Existing Database Upgrades

- **PostgreSQL / Supabase:** Apply migrations `0001` through `0004` in order (`uv run python -m mobility_demand.db.migrate` or `psql "$env:SUPABASE_DB_URL" -f ...`). Every `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` statement in `0004` is safely idempotent against populated tables.
- **SQLite Fallback (`migrate.py`):** `_upgrade_sqlite_schema()` inspects `PRAGMA table_info(...)` on pre-existing `local_mobility_dev.db` files and adds missing `EX-01` columns automatically without recreating tables (`test_sqlite_existing_database_upgrades_add_ex01_columns`).

---

## 4. Verifying Against Live Supabase Cloud (`SUPABASE_DB_URL`)

Live cloud execution requires a valid project connection string in `.env` (never committed):

```powershell
$env:SUPABASE_DB_URL = "postgresql+psycopg://postgres.<project-ref>:<password>@aws-0-<region>.pooler.supabase.com:6543/postgres?sslmode=require"
uv run python -m mobility_demand.db.migrate
```

*Without `SUPABASE_DB_URL`, cloud verification remains honestly reported as `BLOCKED BY CREDENTIALS`.*
