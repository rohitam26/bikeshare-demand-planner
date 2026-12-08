"""Repository abstraction isolating SQL queries from FastAPI routes and services."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

import pandas as pd
from sqlalchemy import select, text
from sqlalchemy.orm import Session, joinedload, sessionmaker

from mobility_demand.db.models import (
    ActualObservationRecord,
    DatasetRecord,
    ForecastExplanationRecord,
    ForecastRunRecord,
    HourlyPredictionRecord,
    ModelVersionRecord,
    PlanningScenarioRecord,
)
from mobility_demand.forecasting.prediction_service import DayForecastPackage

UCI_DATASET_SHA256 = "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f"


class ForecastRepository:
    """Typed repository over operational forecast, explanation, and scenario tables."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def check_connection(self) -> bool:
        """Verify live database connectivity cleanly."""
        try:
            with self._session_factory() as session:
                session.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def seed_reference_metadata(self) -> None:
        """Idempotently ensure reference dataset & evaluated models exist in storage."""
        with self._session_factory() as session:
            ds = session.scalar(
                select(DatasetRecord).where(DatasetRecord.sha256 == UCI_DATASET_SHA256)
            )
            if ds is None:
                session.add(
                    DatasetRecord(
                        name="uci_bike_sharing_hourly",
                        source_url="https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset",
                        sha256=UCI_DATASET_SHA256,
                        row_count=17379,
                        date_start=datetime(2011, 1, 1, 0, 0, tzinfo=UTC),
                        date_end=datetime(2012, 12, 31, 23, 0, tzinfo=UTC),
                        missing_timestamp_count=165,
                    )
                )

            seeds = [
                {
                    "model_key": "hist_gradient_boosting",
                    "model_type": "Feature-Based ML",
                    "version": "1.0.0-tune-r5",
                    "artifact_uri": "artifacts/evaluation/pretest_residual_calibrator.joblib",
                    "artifact_sha256": "9bab0186b49417cab6f5162daad205f90d8ae407ea650c732522d1354f942804",
                    "hyperparameters_json": {
                        "history_days": 365,
                        "max_leaf_nodes": 45,
                        "learning_rate": 0.07,
                        "max_iter": 160,
                        "min_samples_leaf": 15,
                        "l2_regularization": 1.0,
                        "max_bins": 128,
                        "recency_half_life_days": 150.0,
                        "random_seed": 42,
                    },
                    "feature_config_json": {
                        "lags": [24, 168, 336],
                        "include_rolling_stats": True,
                        "include_cyclic_calendar": True,
                    },
                    "holdout_mae": 39.9218,
                    "holdout_rmse": 65.4056,
                    "is_selected": True,
                },
                {
                    "model_key": "seasonal_naive_weekly",
                    "model_type": "Baseline",
                    "version": "1.0.0",
                    "artifact_uri": None,
                    "artifact_sha256": None,
                    "hyperparameters_json": {"seasonal_lag_hours": 168},
                    "feature_config_json": {
                        "lags": [168],
                        "include_rolling_stats": False,
                        "include_cyclic_calendar": False,
                    },
                    "holdout_mae": 62.8776,
                    "holdout_rmse": 110.1835,
                    "is_selected": False,
                },
                {
                    "model_key": "classical_mstl_arima",
                    "model_type": "Classical Time-Series",
                    "version": "1.0.0",
                    "artifact_uri": None,
                    "artifact_sha256": None,
                    "hyperparameters_json": {
                        "arima_order": [2, 0, 1],
                        "history_days": 56,
                        "seasonal_periods": [24, 168],
                    },
                    "feature_config_json": {"seasonal_periods": [24, 168]},
                    "holdout_mae": 67.3867,
                    "holdout_rmse": 101.3570,
                    "is_selected": False,
                },
            ]
            for item in seeds:
                existing = session.scalar(
                    select(ModelVersionRecord).where(
                        ModelVersionRecord.model_key == item["model_key"],
                    )
                )
                if existing is None:
                    session.add(ModelVersionRecord(**item))
                else:
                    existing.model_type = item["model_type"]
                    existing.version = item["version"]
                    existing.artifact_uri = item["artifact_uri"]
                    existing.artifact_sha256 = item["artifact_sha256"]
                    existing.hyperparameters_json = item["hyperparameters_json"]
                    existing.feature_config_json = item["feature_config_json"]
                    existing.holdout_mae = item["holdout_mae"]
                    existing.holdout_rmse = item["holdout_rmse"]
                    existing.is_selected = item["is_selected"]
            session.commit()

    def list_models(self) -> list[ModelVersionRecord]:
        with self._session_factory() as session:
            stmt = select(ModelVersionRecord).order_by(
                ModelVersionRecord.is_selected.desc(), ModelVersionRecord.holdout_mae.asc()
            )
            return list(session.scalars(stmt).all())

    def get_model_by_key(self, model_key: str) -> ModelVersionRecord | None:
        with self._session_factory() as session:
            stmt = (
                select(ModelVersionRecord)
                .where(ModelVersionRecord.model_key == model_key)
                .order_by(ModelVersionRecord.created_at.desc())
            )
            return session.scalars(stmt).first()

    def get_default_dataset(self) -> DatasetRecord | None:
        with self._session_factory() as session:
            stmt = select(DatasetRecord).order_by(DatasetRecord.created_at.asc())
            return session.scalars(stmt).first()

    def get_forecast_by_idempotency_key(self, idempotency_key: str) -> ForecastRunRecord | None:
        with self._session_factory() as session:
            stmt = (
                select(ForecastRunRecord)
                .options(
                    joinedload(ForecastRunRecord.model_version),
                    joinedload(ForecastRunRecord.dataset),
                    joinedload(ForecastRunRecord.hourly_predictions),
                )
                .where(ForecastRunRecord.idempotency_key == idempotency_key)
            )
            return session.scalars(stmt).unique().first()

    def save_forecast_package(
        self,
        *,
        idempotency_key: str,
        dataset_id: str,
        model_version_id: str,
        feature_config: dict[str, Any],
        pkg: DayForecastPackage,
        raw_df: pd.DataFrame | None = None,
    ) -> ForecastRunRecord:
        """Persist forecast run, 24 hourly points, explanations, and optional actuals atomically."""
        exp = pkg.explanation
        rel = pkg.reliability
        target_d = date.fromisoformat(exp.forecast_date)
        origin_dt = pd.Timestamp(pkg.forecast.forecast_origin).tz_localize("UTC").to_pydatetime()

        with self._session_factory() as session:
            run = ForecastRunRecord(
                idempotency_key=idempotency_key,
                dataset_id=dataset_id,
                model_version_id=model_version_id,
                target_date=target_d,
                forecast_origin=origin_dt,
                feature_config_json=feature_config,
                reliability_level=rel.reliability_level,
                is_unusual_day=rel.is_unusual_day,
                operator_message=rel.operator_message,
                calibration_coverage_80=rel.calibration_empirical_coverage_80,
                predicted_daily_total=exp.predicted_daily_total,
                comparable_reference_total=exp.comparable_reference_total,
                model_expected_daily_baseline=exp.model_expected_daily_baseline,
                difference_from_reference=exp.difference_from_reference,
                reliability_reasons_json=list(rel.reasons),
                reconciliation_abs_error=exp.reconciliation_abs_error,
                status="completed",
            )
            session.add(run)
            session.flush()

            for idx, ts in enumerate(pkg.forecast.timestamps):
                iv = rel.hourly_intervals[idx]
                session.add(
                    HourlyPredictionRecord(
                        forecast_run_id=run.id,
                        target_hour=int(ts.hour),
                        target_timestamp=pd.Timestamp(ts).tz_localize("UTC").to_pydatetime(),
                        predicted_demand=round(float(pkg.forecast.predictions[idx]), 4),
                        lower_80=iv.lower_80,
                        upper_80=iv.upper_80,
                        expected_abs_error=iv.expected_abs_error,
                    )
                )

            for ev in exp.daily_evidences:
                session.add(
                    ForecastExplanationRecord(
                        forecast_run_id=run.id,
                        granularity="daily",
                        target_hour=None,
                        peak_rank=None,
                        factor_key=ev.factor,
                        human_label=ev.human_label,
                        direction=ev.direction,
                        contribution_estimate=ev.contribution_estimate,
                        reference_value=ev.reference_value,
                        peak_predicted_demand=exp.predicted_daily_total,
                        comparable_reference_demand=exp.comparable_reference_total,
                        difference_from_reference=exp.difference_from_reference,
                        evidence_method=ev.evidence_method,
                        forecast_time_availability=ev.forecast_time_availability,
                        summary_text=exp.daily_summary_text,
                        non_causal_disclaimer=exp.non_causal_disclaimer,
                    )
                )

            for rank, peak in enumerate(exp.peak_hours, start=1):
                for ev in peak.evidences:
                    session.add(
                        ForecastExplanationRecord(
                            forecast_run_id=run.id,
                            granularity="peak_hour",
                            target_hour=peak.hour,
                            peak_rank=rank,
                            factor_key=ev.factor,
                            human_label=ev.human_label,
                            direction=ev.direction,
                            contribution_estimate=ev.contribution_estimate,
                            reference_value=ev.reference_value,
                            peak_predicted_demand=peak.predicted_demand,
                            comparable_reference_demand=peak.comparable_reference_demand,
                            difference_from_reference=peak.difference_from_reference,
                            evidence_method=ev.evidence_method,
                            forecast_time_availability=ev.forecast_time_availability,
                            summary_text=peak.summary_text,
                            non_causal_disclaimer=exp.non_causal_disclaimer,
                        )
                    )

            if pkg.actual_hourly and raw_df is not None:
                day_str = exp.forecast_date
                day_rows = raw_df[
                    pd.to_datetime(raw_df["timestamp"]).dt.strftime("%Y-%m-%d") == day_str
                ]
                for _, row in day_rows.iterrows():
                    obs_ts = pd.Timestamp(row["timestamp"]).tz_localize("UTC").to_pydatetime()
                    exists = session.scalar(
                        select(ActualObservationRecord).where(
                            ActualObservationRecord.observed_timestamp == obs_ts
                        )
                    )
                    if exists is None:
                        session.add(
                            ActualObservationRecord(
                                dataset_id=dataset_id,
                                observed_timestamp=obs_ts,
                                target_date=target_d,
                                target_hour=int(pd.Timestamp(row["timestamp"]).hour),
                                cnt=float(row["cnt"]),
                                casual=float(row["casual"]) if "casual" in row else 0.0,
                                registered=float(row["registered"]) if "registered" in row else 0.0,
                            )
                        )

            session.commit()

        loaded = self.get_forecast_run(run.id)
        if loaded is None:
            raise RuntimeError("Persisted forecast run could not be reloaded.")
        return loaded

    def list_forecasts(
        self,
        *,
        target_date: date | None = None,
        model_key: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ForecastRunRecord]:
        with self._session_factory() as session:
            stmt = (
                select(ForecastRunRecord)
                .options(
                    joinedload(ForecastRunRecord.model_version),
                    joinedload(ForecastRunRecord.dataset),
                )
                .order_by(ForecastRunRecord.created_at.desc())
                .limit(limit)
                .offset(offset)
            )
            if target_date is not None:
                stmt = stmt.where(ForecastRunRecord.target_date == target_date)
            if model_key is not None:
                stmt = stmt.join(ForecastRunRecord.model_version).where(
                    ModelVersionRecord.model_key == model_key
                )
            return list(session.scalars(stmt).unique().all())

    def get_forecast_run(self, forecast_id: str) -> ForecastRunRecord | None:
        with self._session_factory() as session:
            stmt = (
                select(ForecastRunRecord)
                .options(
                    joinedload(ForecastRunRecord.model_version),
                    joinedload(ForecastRunRecord.dataset),
                    joinedload(ForecastRunRecord.hourly_predictions),
                )
                .where(ForecastRunRecord.id == forecast_id)
            )
            return session.scalars(stmt).unique().first()

    def get_actuals_for_date(self, target_date: date) -> dict[int, float]:
        with self._session_factory() as session:
            stmt = select(ActualObservationRecord).where(
                ActualObservationRecord.target_date == target_date
            )
            rows = session.scalars(stmt).all()
            return {int(r.target_hour): float(r.cnt) for r in rows}

    def get_explanations_for_run(self, forecast_id: str) -> list[ForecastExplanationRecord]:
        with self._session_factory() as session:
            stmt = (
                select(ForecastExplanationRecord)
                .where(ForecastExplanationRecord.forecast_run_id == forecast_id)
                .order_by(
                    ForecastExplanationRecord.granularity.asc(),
                    ForecastExplanationRecord.target_hour.asc(),
                )
            )
            return list(session.scalars(stmt).all())

    def create_planning_scenario(
        self,
        *,
        base_forecast_run_id: str,
        scenario_name: str,
        demand_multiplier: float,
        fleet_capacity: int,
        notes: str = "",
    ) -> PlanningScenarioRecord:
        run = self.get_forecast_run(base_forecast_run_id)
        if run is None:
            raise ValueError(f"Forecast run '{base_forecast_run_id}' not found.")

        adjusted_daily = round(
            sum(p.predicted_demand * demand_multiplier for p in run.hourly_predictions), 2
        )
        adjusted_peak = round(
            max(
                (p.predicted_demand * demand_multiplier for p in run.hourly_predictions),
                default=0.0,
            ),
            2,
        )
        util_pct = round((adjusted_peak / float(fleet_capacity)) * 100.0, 2)

        with self._session_factory() as session:
            scenario = PlanningScenarioRecord(
                base_forecast_run_id=base_forecast_run_id,
                scenario_name=scenario_name,
                is_hypothetical=True,
                demand_multiplier=demand_multiplier,
                fleet_capacity=fleet_capacity,
                adjusted_daily_total=adjusted_daily,
                adjusted_peak_demand=adjusted_peak,
                capacity_utilization_pct=util_pct,
                notes=notes,
            )
            session.add(scenario)
            session.commit()
            session.refresh(scenario)
            return scenario

    def get_planning_scenario(self, scenario_id: str) -> PlanningScenarioRecord | None:
        with self._session_factory() as session:
            stmt = select(PlanningScenarioRecord).where(PlanningScenarioRecord.id == scenario_id)
            return session.scalars(stmt).first()

    def list_planning_scenarios(
        self, *, base_forecast_run_id: str | None = None, limit: int = 20
    ) -> list[PlanningScenarioRecord]:
        with self._session_factory() as session:
            stmt = (
                select(PlanningScenarioRecord)
                .order_by(PlanningScenarioRecord.created_at.desc())
                .limit(limit)
            )
            if base_forecast_run_id is not None:
                stmt = stmt.where(
                    PlanningScenarioRecord.base_forecast_run_id == base_forecast_run_id
                )
            return list(session.scalars(stmt).all())
