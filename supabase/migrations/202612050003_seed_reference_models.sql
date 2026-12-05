-- Migration 0003: Idempotent seed metadata for verified UCI dataset & evaluated model versions
-- Metrics match reports/model_comparison.csv (untouched 28-day holdout 2012-12-04..2012-12-31).

BEGIN;

INSERT INTO datasets (
    name,
    source_url,
    sha256,
    row_count,
    date_start,
    date_end,
    missing_timestamp_count
)
VALUES (
    'uci_bike_sharing_hourly',
    'https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset',
    'e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f',
    17379,
    '2011-01-01 00:00:00+00',
    '2012-12-31 23:00:00+00',
    165
)
ON CONFLICT (sha256) DO NOTHING;

INSERT INTO model_versions (
    model_key,
    model_type,
    version,
    artifact_uri,
    artifact_sha256,
    hyperparameters_json,
    feature_config_json,
    holdout_mae,
    holdout_rmse,
    is_selected
)
VALUES
(
    'hist_gradient_boosting',
    'Feature-Based ML',
    '1.0.0-tune-c4',
    'artifacts/evaluation/pretest_residual_calibrator.joblib',
    '205489d6b3036e56e33e9f79cb14e29f51b1bd5362947d658f86358cf746c645',
    '{"history_days": 365, "max_leaf_nodes": 31, "learning_rate": 0.1, "max_iter": 150, "min_samples_leaf": 20, "l2_regularization": 0.5, "random_seed": 42}'::jsonb,
    '{"lags": [24, 168, 336], "include_rolling_stats": true, "include_cyclic_calendar": true}'::jsonb,
    41.1099,
    68.2840,
    TRUE
),
(
    'seasonal_naive_weekly',
    'Baseline',
    '1.0.0',
    NULL,
    NULL,
    '{"seasonal_lag_hours": 168}'::jsonb,
    '{"lags": [168], "include_rolling_stats": false, "include_cyclic_calendar": false}'::jsonb,
    62.8776,
    110.1835,
    FALSE
),
(
    'classical_mstl_arima',
    'Classical Time-Series',
    '1.0.0',
    NULL,
    NULL,
    '{"arima_order": [2, 0, 1], "history_days": 56, "seasonal_periods": [24, 168]}'::jsonb,
    '{"seasonal_periods": [24, 168]}'::jsonb,
    67.3867,
    101.3570,
    FALSE
)
ON CONFLICT (model_key, version) DO NOTHING;

COMMIT;
