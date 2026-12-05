-- Migration 0001: Initial operational PostgreSQL schema for Bike-Share Demand Planner
-- Additive and ordered migration creating the 7 operational tables, PK/FK relationships,
-- data-integrity CHECK constraints, indexes, and automatic updated_at triggers.

BEGIN;

CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TABLE IF NOT EXISTS datasets (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name TEXT NOT NULL,
    source_url TEXT NOT NULL,
    sha256 CHAR(64) NOT NULL UNIQUE,
    row_count INTEGER NOT NULL CHECK (row_count > 0),
    date_start TIMESTAMPTZ NOT NULL,
    date_end TIMESTAMPTZ NOT NULL,
    missing_timestamp_count INTEGER NOT NULL DEFAULT 0 CHECK (missing_timestamp_count >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (date_end >= date_start)
);

CREATE TABLE IF NOT EXISTS model_versions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    model_key TEXT NOT NULL,
    model_type TEXT NOT NULL,
    version TEXT NOT NULL,
    artifact_uri TEXT,
    artifact_sha256 CHAR(64),
    hyperparameters_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    feature_config_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    holdout_mae DOUBLE PRECISION CHECK (holdout_mae IS NULL OR holdout_mae >= 0),
    holdout_rmse DOUBLE PRECISION CHECK (holdout_rmse IS NULL OR holdout_rmse >= 0),
    is_selected BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (model_key, version)
);

CREATE INDEX IF NOT EXISTS idx_model_versions_selected
    ON model_versions (model_key, is_selected);

CREATE TABLE IF NOT EXISTS forecast_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    idempotency_key TEXT NOT NULL UNIQUE,
    dataset_id UUID NOT NULL REFERENCES datasets (id) ON DELETE RESTRICT,
    model_version_id UUID NOT NULL REFERENCES model_versions (id) ON DELETE RESTRICT,
    target_date DATE NOT NULL,
    forecast_origin TIMESTAMPTZ NOT NULL,
    feature_config_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    reliability_level TEXT NOT NULL CHECK (
        reliability_level IN ('Normal', 'Elevated Uncertainty', 'High Uncertainty')
    ),
    is_unusual_day BOOLEAN NOT NULL DEFAULT FALSE,
    operator_message TEXT NOT NULL,
    calibration_coverage_80 DOUBLE PRECISION CHECK (
        calibration_coverage_80 >= 0.0 AND calibration_coverage_80 <= 1.0
    ),
    predicted_daily_total DOUBLE PRECISION NOT NULL CHECK (predicted_daily_total >= 0.0),
    comparable_reference_total DOUBLE PRECISION NOT NULL CHECK (comparable_reference_total >= 0.0),
    reconciliation_abs_error DOUBLE PRECISION CHECK (
        reconciliation_abs_error IS NULL OR reconciliation_abs_error >= 0.0
    ),
    status TEXT NOT NULL DEFAULT 'completed' CHECK (status IN ('completed', 'failed')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (forecast_origin < target_date::timestamptz)
);

CREATE INDEX IF NOT EXISTS idx_forecast_runs_lookup
    ON forecast_runs (target_date, model_version_id, created_at DESC);

CREATE TABLE IF NOT EXISTS hourly_predictions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    forecast_run_id UUID NOT NULL REFERENCES forecast_runs (id) ON DELETE CASCADE,
    target_hour SMALLINT NOT NULL CHECK (target_hour BETWEEN 0 AND 23),
    target_timestamp TIMESTAMPTZ NOT NULL,
    predicted_demand DOUBLE PRECISION NOT NULL CHECK (predicted_demand >= 0.0),
    lower_80 DOUBLE PRECISION NOT NULL CHECK (lower_80 >= 0.0),
    upper_80 DOUBLE PRECISION NOT NULL CHECK (upper_80 >= lower_80),
    expected_abs_error DOUBLE PRECISION NOT NULL CHECK (expected_abs_error >= 0.0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (forecast_run_id, target_hour)
);

CREATE INDEX IF NOT EXISTS idx_hourly_predictions_run
    ON hourly_predictions (forecast_run_id, target_hour);

CREATE TABLE IF NOT EXISTS forecast_explanations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    forecast_run_id UUID NOT NULL REFERENCES forecast_runs (id) ON DELETE CASCADE,
    granularity TEXT NOT NULL CHECK (granularity IN ('daily', 'peak_hour')),
    target_hour SMALLINT CHECK (target_hour IS NULL OR target_hour BETWEEN 0 AND 23),
    factor_key TEXT NOT NULL,
    human_label TEXT NOT NULL,
    direction TEXT NOT NULL CHECK (direction IN ('increases', 'decreases', 'neutral')),
    contribution_estimate DOUBLE PRECISION NOT NULL,
    reference_value DOUBLE PRECISION NOT NULL,
    evidence_method TEXT NOT NULL,
    forecast_time_availability TEXT NOT NULL,
    summary_text TEXT NOT NULL,
    non_causal_disclaimer TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_forecast_explanations_run
    ON forecast_explanations (forecast_run_id, granularity, target_hour);

CREATE TABLE IF NOT EXISTS planning_scenarios (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    base_forecast_run_id UUID NOT NULL REFERENCES forecast_runs (id) ON DELETE RESTRICT,
    scenario_name TEXT NOT NULL,
    is_hypothetical BOOLEAN NOT NULL DEFAULT TRUE CHECK (is_hypothetical = TRUE),
    demand_multiplier DOUBLE PRECISION NOT NULL CHECK (demand_multiplier > 0.0 AND demand_multiplier <= 5.0),
    fleet_capacity INTEGER NOT NULL CHECK (fleet_capacity > 0),
    adjusted_daily_total DOUBLE PRECISION NOT NULL CHECK (adjusted_daily_total >= 0.0),
    adjusted_peak_demand DOUBLE PRECISION NOT NULL CHECK (adjusted_peak_demand >= 0.0),
    capacity_utilization_pct DOUBLE PRECISION NOT NULL CHECK (capacity_utilization_pct >= 0.0),
    notes TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_planning_scenarios_run
    ON planning_scenarios (base_forecast_run_id, created_at DESC);

CREATE TABLE IF NOT EXISTS actual_observations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    dataset_id UUID NOT NULL REFERENCES datasets (id) ON DELETE RESTRICT,
    observed_timestamp TIMESTAMPTZ NOT NULL UNIQUE,
    target_date DATE NOT NULL,
    target_hour SMALLINT NOT NULL CHECK (target_hour BETWEEN 0 AND 23),
    cnt DOUBLE PRECISION NOT NULL CHECK (cnt >= 0.0),
    casual DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (casual >= 0.0),
    registered DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (registered >= 0.0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_actual_observations_date_hour
    ON actual_observations (target_date, target_hour);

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
        EXECUTE format(
            'DROP TRIGGER IF EXISTS trg_%I_updated_at ON %I; '
            'CREATE TRIGGER trg_%I_updated_at BEFORE UPDATE ON %I '
            'FOR EACH ROW EXECUTE FUNCTION set_updated_at();',
            tbl, tbl, tbl, tbl
        );
    END LOOP;
END;
$$;

COMMIT;

-- Reversible rollback reference (run only on explicit approval):
-- DROP TABLE IF EXISTS actual_observations, planning_scenarios, forecast_explanations,
--     hourly_predictions, forecast_runs, model_versions, datasets CASCADE;
-- DROP FUNCTION IF EXISTS set_updated_at();
