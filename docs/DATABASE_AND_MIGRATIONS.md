# Supabase PostgreSQL Database & Migrations Guide

This document describes the operational persistence layer implemented in Phase 1 (`supabase/migrations/` and `src/mobility_demand/db/`).

---

## 1. Purpose & Integration Boundary

- **Operational Store (Supabase PostgreSQL):** Persists dataset provenance (`datasets`), evaluated model versions (`model_versions`), idempotent forecast runs (`forecast_runs`), 24-hour predictions (`hourly_predictions`), model-faithful explanations (`forecast_explanations`), hypothetical planning scenarios (`planning_scenarios`), and observed ground truth (`actual_observations`).
- **Least-Privilege Access:** Only the FastAPI backend connects to PostgreSQL via `MOBILITY_DATABASE_URL` (or `SUPABASE_DB_URL`). The Streamlit frontend communicates solely with FastAPI over HTTP (`MOBILITY_API_BASE_URL`) and never holds database passwords or Supabase `service_role` keys.
- **Additive Migrations:** Never run destructive `DROP` statements against populated environments without explicit approval.

---

## 2. Ordered SQL Migrations

| Order | File | Responsibility |
|---:|---|---|
| 1 | `supabase/migrations/202612050001_initial_schema.sql` | Creates the 7 relational tables, PK/FK keys, domain `CHECK` constraints, `UNIQUE` constraints (`idempotency_key`, `datasets.sha256`), indexes, and `set_updated_at()` triggers. |
| 2 | `supabase/migrations/202612050002_rls_and_policies.sql` | Enables Row Level Security (`ENABLE ROW LEVEL SECURITY`) on all tables; grants read-only `SELECT` to `authenticated` role and keeps writes restricted to the backend service role cleanly. |
| 3 | `supabase/migrations/202612050003_seed_reference_models.sql` | Idempotent `ON CONFLICT DO NOTHING` seed for `uci_bike_sharing_hourly` (`17,379` rows, SHA-256 `e03de4...`) and the 3 verified model families matching `reports/model_comparison.csv`. |

---

## 3. Connection Configuration

Set one of these environment variables in `.env` (never committed):

```text
# Option A: Supabase PostgreSQL connection string (Pooler or Direct with SSL)
SUPABASE_DB_URL=postgresql+psycopg://postgres.<project-ref>:<password>@aws-0-<region>.pooler.supabase.com:6543/postgres?sslmode=require

# Option B: Generic / Local Docker PostgreSQL override
MOBILITY_DATABASE_URL=postgresql+psycopg://mobility:mobility_dev@localhost:5432/mobility_demand

# Option C: Local SQLite development fallback (default if neither Postgres URL is set)
MOBILITY_DATABASE_URL=sqlite:///artifacts/local_mobility_dev.db
```

---

## 4. Applying Migrations to Supabase / PostgreSQL

Using `psql` (or Supabase SQL Editor running files `0001`, `0002`, `0003` in order):

```powershell
psql "$env:SUPABASE_DB_URL" -f supabase/migrations/202612050001_initial_schema.sql
psql "$env:SUPABASE_DB_URL" -f supabase/migrations/202612050002_rls_and_policies.sql
psql "$env:SUPABASE_DB_URL" -f supabase/migrations/202612050003_seed_reference_models.sql
```

Or via Python (`uv run python -m mobility_demand.db.migrate`) when executing against a local SQLite dev DB or PostgreSQL endpoint cleanly.

---

## 5. Troubleshooting

- **SSL Required on Supabase:** Append `?sslmode=require` to `SUPABASE_DB_URL`.
- **`service_role` Role Missing on Local Postgres:** Migration `0002` checks `pg_roles` safely inside `DO $$ ... END $$;` so local PostgreSQL instances without Supabase-managed roles apply cleanly without failure.
- **SQLite Fallback Notice:** When no PostgreSQL URL is configured, `ForecastRepository` automatically uses a SQLAlchemy-compatible SQLite file (`artifacts/local_mobility_dev.db`) for offline local development and automated `pytest` suites.
