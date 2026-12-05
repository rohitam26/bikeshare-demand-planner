-- Migration 0002: Row Level Security (RLS) and least-privilege access policies
-- Ensures anonymous/client roles cannot mutate forecast lineage or seed metadata directly.
-- Write operations execute exclusively via the FastAPI backend connection.

BEGIN;

DO $$
DECLARE
    tbl TEXT;
BEGIN
    FOREACH tbl IN ARRAY ARRAY[
        'datasets',
        'model_versions',
        'forecast_runs',
        'hourly_predictions',
        'forecast_explanations',
        'planning_scenarios',
        'actual_observations'
    ]
    LOOP
        EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY;', tbl);

        IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
            EXECUTE format(
                'DROP POLICY IF EXISTS authenticated_read_%I ON %I; '
                'CREATE POLICY authenticated_read_%I ON %I FOR SELECT TO authenticated USING (true);',
                tbl, tbl, tbl, tbl
            );
        END IF;

        IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'service_role') THEN
            EXECUTE format(
                'DROP POLICY IF EXISTS service_role_all_%I ON %I; '
                'CREATE POLICY service_role_all_%I ON %I FOR ALL TO service_role USING (true) WITH CHECK (true);',
                tbl, tbl, tbl, tbl
            );
        END IF;
    END LOOP;
END;
$$;

COMMIT;
