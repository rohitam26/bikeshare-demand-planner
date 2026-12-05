-- Migration 0004: Persist exact baseline references & peak expectations (Fixes EX-01)
-- Additive and backwards-compatible with existing rows.

BEGIN;

ALTER TABLE forecast_runs
    ADD COLUMN IF NOT EXISTS model_expected_daily_baseline DOUBLE PRECISION NULL,
    ADD COLUMN IF NOT EXISTS difference_from_reference DOUBLE PRECISION NULL,
    ADD COLUMN IF NOT EXISTS reliability_reasons_json JSONB NOT NULL DEFAULT '[]'::jsonb;

ALTER TABLE forecast_explanations
    ADD COLUMN IF NOT EXISTS peak_rank SMALLINT NULL,
    ADD COLUMN IF NOT EXISTS peak_predicted_demand DOUBLE PRECISION NULL,
    ADD COLUMN IF NOT EXISTS comparable_reference_demand DOUBLE PRECISION NULL,
    ADD COLUMN IF NOT EXISTS difference_from_reference DOUBLE PRECISION NULL;

COMMIT;

-- Reversible rollback reference:
-- ALTER TABLE forecast_explanations
--     DROP COLUMN IF EXISTS peak_rank,
--     DROP COLUMN IF EXISTS peak_predicted_demand,
--     DROP COLUMN IF EXISTS comparable_reference_demand,
--     DROP COLUMN IF EXISTS difference_from_reference;
-- ALTER TABLE forecast_runs
--     DROP COLUMN IF EXISTS model_expected_daily_baseline,
--     DROP COLUMN IF EXISTS difference_from_reference,
--     DROP COLUMN IF EXISTS reliability_reasons_json;
