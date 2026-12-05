"""SQLAlchemy 2.0 operational models matching supabase/migrations/202612050001_initial_schema.sql."""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _uuid_str() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    """Declarative base shared across all operational persistence models."""


class DatasetRecord(Base):
    __tablename__ = "datasets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    source_url: Mapped[str] = mapped_column(Text, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    date_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    date_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    missing_timestamp_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    __table_args__ = (CheckConstraint("row_count > 0", name="ck_datasets_row_count_pos"),)


class ModelVersionRecord(Base):
    __tablename__ = "model_versions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    model_key: Mapped[str] = mapped_column(Text, nullable=False)
    model_type: Mapped[str] = mapped_column(Text, nullable=False)
    version: Mapped[str] = mapped_column(Text, nullable=False)
    artifact_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    artifact_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    hyperparameters_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    feature_config_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    holdout_mae: Mapped[float | None] = mapped_column(Float, nullable=True)
    holdout_rmse: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_selected: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    __table_args__ = (UniqueConstraint("model_key", "version", name="uq_model_key_version"),)


class ForecastRunRecord(Base):
    __tablename__ = "forecast_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    idempotency_key: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    dataset_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("datasets.id", ondelete="RESTRICT"), nullable=False
    )
    model_version_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("model_versions.id", ondelete="RESTRICT"), nullable=False
    )
    target_date: Mapped[date] = mapped_column(Date, nullable=False)
    forecast_origin: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    feature_config_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    reliability_level: Mapped[str] = mapped_column(Text, nullable=False)
    is_unusual_day: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    operator_message: Mapped[str] = mapped_column(Text, nullable=False)
    calibration_coverage_80: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_daily_total: Mapped[float] = mapped_column(Float, nullable=False)
    comparable_reference_total: Mapped[float] = mapped_column(Float, nullable=False)
    model_expected_daily_baseline: Mapped[float | None] = mapped_column(Float, nullable=True)
    difference_from_reference: Mapped[float | None] = mapped_column(Float, nullable=True)
    reliability_reasons_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    reconciliation_abs_error: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="completed")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    dataset: Mapped[DatasetRecord] = relationship()
    model_version: Mapped[ModelVersionRecord] = relationship()
    hourly_predictions: Mapped[list[HourlyPredictionRecord]] = relationship(
        back_populates="forecast_run",
        cascade="all, delete-orphan",
        order_by="HourlyPredictionRecord.target_hour",
    )
    explanations: Mapped[list[ForecastExplanationRecord]] = relationship(
        back_populates="forecast_run",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        CheckConstraint(
            "reliability_level IN ('Normal', 'Elevated Uncertainty', 'High Uncertainty')",
            name="ck_forecast_runs_reliability",
        ),
        CheckConstraint("predicted_daily_total >= 0.0", name="ck_forecast_runs_total_nonneg"),
    )


class HourlyPredictionRecord(Base):
    __tablename__ = "hourly_predictions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    forecast_run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("forecast_runs.id", ondelete="CASCADE"), nullable=False
    )
    target_hour: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    target_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    predicted_demand: Mapped[float] = mapped_column(Float, nullable=False)
    lower_80: Mapped[float] = mapped_column(Float, nullable=False)
    upper_80: Mapped[float] = mapped_column(Float, nullable=False)
    expected_abs_error: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    forecast_run: Mapped[ForecastRunRecord] = relationship(back_populates="hourly_predictions")

    __table_args__ = (
        UniqueConstraint("forecast_run_id", "target_hour", name="uq_hourly_run_hour"),
        CheckConstraint("target_hour >= 0 AND target_hour <= 23", name="ck_hourly_hour_range"),
        CheckConstraint("predicted_demand >= 0.0", name="ck_hourly_pred_nonneg"),
        CheckConstraint("upper_80 >= lower_80", name="ck_hourly_band_valid"),
    )


class ForecastExplanationRecord(Base):
    __tablename__ = "forecast_explanations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    forecast_run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("forecast_runs.id", ondelete="CASCADE"), nullable=False
    )
    granularity: Mapped[str] = mapped_column(Text, nullable=False)
    target_hour: Mapped[int | None] = mapped_column(SmallInteger, nullable=True)
    peak_rank: Mapped[int | None] = mapped_column(SmallInteger, nullable=True)
    factor_key: Mapped[str] = mapped_column(Text, nullable=False)
    human_label: Mapped[str] = mapped_column(Text, nullable=False)
    direction: Mapped[str] = mapped_column(Text, nullable=False)
    contribution_estimate: Mapped[float] = mapped_column(Float, nullable=False)
    reference_value: Mapped[float] = mapped_column(Float, nullable=False)
    peak_predicted_demand: Mapped[float | None] = mapped_column(Float, nullable=True)
    comparable_reference_demand: Mapped[float | None] = mapped_column(Float, nullable=True)
    difference_from_reference: Mapped[float | None] = mapped_column(Float, nullable=True)
    evidence_method: Mapped[str] = mapped_column(Text, nullable=False)
    forecast_time_availability: Mapped[str] = mapped_column(Text, nullable=False)
    summary_text: Mapped[str] = mapped_column(Text, nullable=False)
    non_causal_disclaimer: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    forecast_run: Mapped[ForecastRunRecord] = relationship(back_populates="explanations")

    __table_args__ = (
        CheckConstraint("granularity IN ('daily', 'peak_hour')", name="ck_exp_granularity"),
        CheckConstraint(
            "direction IN ('increases', 'decreases', 'neutral')",
            name="ck_exp_direction",
        ),
    )


class PlanningScenarioRecord(Base):
    __tablename__ = "planning_scenarios"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    base_forecast_run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("forecast_runs.id", ondelete="RESTRICT"), nullable=False
    )
    scenario_name: Mapped[str] = mapped_column(Text, nullable=False)
    is_hypothetical: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    demand_multiplier: Mapped[float] = mapped_column(Float, nullable=False)
    fleet_capacity: Mapped[int] = mapped_column(Integer, nullable=False)
    adjusted_daily_total: Mapped[float] = mapped_column(Float, nullable=False)
    adjusted_peak_demand: Mapped[float] = mapped_column(Float, nullable=False)
    capacity_utilization_pct: Mapped[float] = mapped_column(Float, nullable=False)
    notes: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    base_forecast_run: Mapped[ForecastRunRecord] = relationship()

    __table_args__ = (
        CheckConstraint("is_hypothetical = TRUE", name="ck_scenario_hypothetical"),
        CheckConstraint(
            "demand_multiplier > 0.0 AND demand_multiplier <= 5.0",
            name="ck_scenario_multiplier",
        ),
        CheckConstraint("fleet_capacity > 0", name="ck_scenario_fleet_pos"),
    )


class ActualObservationRecord(Base):
    __tablename__ = "actual_observations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    dataset_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("datasets.id", ondelete="RESTRICT"), nullable=False
    )
    observed_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, unique=True
    )
    target_date: Mapped[date] = mapped_column(Date, nullable=False)
    target_hour: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    cnt: Mapped[float] = mapped_column(Float, nullable=False)
    casual: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    registered: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    __table_args__ = (
        CheckConstraint("target_hour >= 0 AND target_hour <= 23", name="ck_actual_hour_range"),
        CheckConstraint("cnt >= 0.0", name="ck_actual_cnt_nonneg"),
    )
