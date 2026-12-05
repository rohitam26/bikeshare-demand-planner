"""Unit and integration tests for SQL migrations, engine resolution, and repository persistence."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

from mobility_demand.data.loader import load_hourly_data
from mobility_demand.db.migrate import list_sql_migrations, run_migrations
from mobility_demand.db.repository import UCI_DATASET_SHA256, ForecastRepository
from mobility_demand.db.session import create_session_factory, resolve_database_url
from mobility_demand.forecasting.prediction_service import (
    build_selectable_model,
    create_forecast_package_for_day,
)
from mobility_demand.uncertainty import ResidualCalibrator


def test_sql_migrations_present_ordered_and_complete() -> None:
    migrations = list_sql_migrations()
    names = [p.name for p in migrations]
    assert names == [
        "202612050001_initial_schema.sql",
        "202612050002_rls_and_policies.sql",
        "202612050003_seed_reference_models.sql",
    ]

    schema_sql = migrations[0].read_text(encoding="utf-8")
    for table_name in (
        "datasets",
        "model_versions",
        "forecast_runs",
        "hourly_predictions",
        "forecast_explanations",
        "planning_scenarios",
        "actual_observations",
    ):
        assert f"CREATE TABLE IF NOT EXISTS {table_name}" in schema_sql
    assert "rollback reference" in schema_sql.lower()

    rls_sql = migrations[1].read_text(encoding="utf-8")
    assert "ENABLE ROW LEVEL SECURITY" in rls_sql
    assert "pg_roles" in rls_sql


def test_resolve_database_url_normalizes_postgres_dialects(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("SUPABASE_DB_URL", raising=False)
    monkeypatch.delenv("MOBILITY_DATABASE_URL", raising=False)

    assert resolve_database_url("postgres://user:pass@host:5432/db").startswith(
        "postgresql+psycopg://user:pass@host:5432/db"
    )
    assert resolve_database_url("postgresql://user:pass@host:5432/db").startswith(
        "postgresql+psycopg://user:pass@host:5432/db"
    )
    default_url = resolve_database_url()
    assert default_url.startswith("sqlite:///")


def test_migrations_and_repository_roundtrip(tmp_path: Path) -> None:
    db_file = tmp_path / "phase1_repo_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    # Running migrations twice must be idempotent
    engine = run_migrations(db_url)
    engine.dispose()
    engine = run_migrations(db_url)

    inspector = inspect(engine)
    assert {
        "datasets",
        "model_versions",
        "forecast_runs",
        "hourly_predictions",
        "forecast_explanations",
        "planning_scenarios",
        "actual_observations",
    }.issubset(set(inspector.get_table_names()))

    repo = ForecastRepository(create_session_factory(engine))
    assert repo.check_connection() is True

    dataset = repo.get_default_dataset()
    assert dataset is not None
    assert dataset.sha256 == UCI_DATASET_SHA256

    models = repo.list_models()
    assert len(models) == 3
    selected = repo.get_model_by_key("hist_gradient_boosting")
    assert selected is not None
    assert selected.is_selected is True
    assert selected.holdout_mae == pytest.approx(41.1099)

    df = load_hourly_data()
    model = build_selectable_model("seasonal_naive_weekly", random_seed=42)
    calibrator = ResidualCalibrator(
        q10_by_hour={h: -25.0 for h in range(24)},
        q90_by_hour={h: 25.0 for h in range(24)},
        mae_by_hour={h: 15.0 for h in range(24)},
        global_q10=-25.0,
        global_q90=25.0,
        global_mae=15.0,
        empirical_coverage_80=0.80,
        calibration_rows=100,
    )
    pkg = create_forecast_package_for_day(
        full_df=df,
        target_date="2012-12-04",
        model=model,
        calibrator=calibrator,
        include_actuals=True,
    )

    run = repo.save_forecast_package(
        idempotency_key="2012-12-04:seasonal_naive_weekly:1",
        dataset_id=dataset.id,
        model_version_id=repo.get_model_by_key("seasonal_naive_weekly").id,  # type: ignore[union-attr]
        feature_config={"seasonal_lag_hours": 168},
        pkg=pkg,
        raw_df=df,
    )
    assert len(run.hourly_predictions) == 24
    assert len(repo.get_explanations_for_run(run.id)) > 0
    assert len(repo.get_actuals_for_date(run.target_date)) == 24

    scenario = repo.create_planning_scenario(
        base_forecast_run_id=run.id,
        scenario_name="Unit Test Surge",
        demand_multiplier=1.2,
        fleet_capacity=1500,
    )
    assert scenario.is_hypothetical is True
    assert scenario.adjusted_daily_total > run.predicted_daily_total

    # Verify DB CHECK constraint prevents storing non-hypothetical planning scenarios
    with engine.begin() as conn:
        with pytest.raises(IntegrityError):
            conn.execute(
                text(
                    "INSERT INTO planning_scenarios "
                    "(id, base_forecast_run_id, scenario_name, is_hypothetical, "
                    "demand_multiplier, fleet_capacity, adjusted_daily_total, "
                    "adjusted_peak_demand, capacity_utilization_pct, notes) "
                    "VALUES ('bad-id', :run_id, 'Invalid', 0, 1.0, 1000, 100.0, 10.0, 1.0, '')"
                ),
                {"run_id": run.id},
            )
    engine.dispose()
