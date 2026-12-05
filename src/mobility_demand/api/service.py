"""Service layer orchestrating forecasting, integrity checks, and repository persistence."""

from __future__ import annotations

from datetime import UTC, date, datetime
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from mobility_demand.api.schemas import (
    CreateForecastRequest,
    CreateScenarioRequest,
    ExplanationEvidenceOut,
    ForecastDetailResponse,
    ForecastExplanationsResponse,
    ForecastListResponse,
    ForecastRunSummaryOut,
    HealthResponse,
    HourlyPredictionOut,
    ModelCatalogResponse,
    ModelVersionOut,
    OperationalRecommendationOut,
    PeakHourExplanationOut,
    ReliabilityAssessmentOut,
    ScenarioResponse,
)
from mobility_demand.config import DEFAULT_CONFIG
from mobility_demand.data.loader import compute_sha256, load_hourly_data
from mobility_demand.db.models import ForecastExplanationRecord, ForecastRunRecord
from mobility_demand.db.repository import ForecastRepository
from mobility_demand.explainability.schema import (
    DailyForecastExplanation,
    ExplanationEvidence,
    PeakHourExplanation,
)
from mobility_demand.forecasting.prediction_service import (
    build_selectable_model,
    create_forecast_package_for_day,
)
from mobility_demand.recommendations.operator_advisor import generate_operational_recommendations
from mobility_demand.uncertainty import ResidualCalibrator
from mobility_demand.uncertainty.calibrator import (
    DayReliabilityAssessment,
    HourlyUncertaintyInterval,
)

CALIBRATOR_ARTIFACT_SHA256 = "205489d6b3036e56e33e9f79cb14e29f51b1bd5362947d658f86358cf746c645"


class ResourceNotFoundError(LookupError):
    """Raised when a requested model, forecast run, or scenario does not exist."""


class InvalidForecastRequestError(ValueError):
    """Raised when an invalid model key or out-of-range target date is requested."""


@lru_cache(maxsize=1)
def _load_cached_hourly_dataframe() -> pd.DataFrame:
    """Load and cache the verified hourly bike-sharing dataset."""
    return load_hourly_data()


@lru_cache(maxsize=1)
def _load_verified_calibrator() -> ResidualCalibrator:
    """Verify SHA-256 digest before loading the pre-test residual calibrator."""
    cal_path: Path = (
        DEFAULT_CONFIG.artifacts_dir / "evaluation" / "pretest_residual_calibrator.joblib"
    )
    if not cal_path.exists():
        raise FileNotFoundError(f"Required calibrator artifact missing: {cal_path}")

    actual_sha = compute_sha256(cal_path)
    if actual_sha.lower() != CALIBRATOR_ARTIFACT_SHA256.lower():
        raise RuntimeError(
            f"Calibrator artifact SHA-256 mismatch: expected {CALIBRATOR_ARTIFACT_SHA256}, "
            f"got {actual_sha}"
        )
    calibrator = joblib.load(cal_path)
    if not isinstance(calibrator, ResidualCalibrator):
        raise TypeError("Loaded calibrator artifact is not a ResidualCalibrator instance.")
    return calibrator


def _build_default_idempotency_key(req: CreateForecastRequest) -> str:
    return f"{req.target_date.isoformat()}:{req.model_key}:{int(req.include_actuals)}"


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _record_to_evidence_out(
    rec: ForecastExplanationRecord, *, selected_model: str, target_date: date
) -> ExplanationEvidenceOut:
    context = (
        f"Day summary for {target_date.isoformat()}"
        if rec.granularity == "daily"
        else f"Peak hour {rec.target_hour:02d}:00 on {target_date.isoformat()}"
    )
    limitation = (
        "Heuristic attribution"
        if rec.evidence_method == "reference_profile_comparison"
        else "Model-internal historical pattern attribution; non-causal."
    )
    return ExplanationEvidenceOut(
        factor=rec.factor_key,
        human_label=rec.human_label,
        direction=rec.direction,  # type: ignore[arg-type]
        contribution_estimate=rec.contribution_estimate,
        reference_value=rec.reference_value,
        selected_model=selected_model,
        prediction_context=context,
        forecast_time_availability=rec.forecast_time_availability,
        evidence_method=rec.evidence_method,
        reliability_limitation=limitation,
    )


def _hydrate_explanations(
    run: ForecastRunRecord, explanation_rows: list[ForecastExplanationRecord]
) -> ForecastExplanationsResponse:
    selected_model = run.model_version.model_key
    model_type = run.model_version.model_type
    origin_str = _ensure_utc(run.forecast_origin).strftime("%Y-%m-%d %H:%M")

    daily_rows = [r for r in explanation_rows if r.granularity == "daily"]
    peak_rows = [r for r in explanation_rows if r.granularity == "peak_hour"]

    daily_summary = (
        daily_rows[0].summary_text
        if daily_rows
        else f"Daily total forecast of {run.predicted_daily_total:.0f} rides."
    )
    disclaimer = (
        explanation_rows[0].non_causal_disclaimer
        if explanation_rows
        else (
            "Factor contributions reflect historical demand and calendar patterns available "
            "before the day begins; they measure statistical attribution rather than causal effects."
        )
    )
    daily_evidences = [
        _record_to_evidence_out(r, selected_model=selected_model, target_date=run.target_date)
        for r in daily_rows
    ]

    hourly_by_hour = {p.target_hour: p for p in run.hourly_predictions}
    peak_groups: dict[int, list[ForecastExplanationRecord]] = {}
    for row in peak_rows:
        if row.target_hour is not None:
            peak_groups.setdefault(int(row.target_hour), []).append(row)

    peak_hours: list[PeakHourExplanationOut] = []
    for hour in sorted(peak_groups):
        group = peak_groups[hour]
        pred_row = hourly_by_hour.get(hour)
        pred_val = float(pred_row.predicted_demand) if pred_row else 0.0
        evidences = [
            _record_to_evidence_out(r, selected_model=selected_model, target_date=run.target_date)
            for r in group
        ]
        # Reference baseline is reconstructed consistently when persisted independently
        net_delta = sum(e.contribution_estimate for e in evidences)
        ref_val = max(0.0, round(pred_val - net_delta, 2))
        diff = round(pred_val - ref_val, 2)
        ts_str = (
            _ensure_utc(pred_row.target_timestamp).strftime("%Y-%m-%d %H:%M")
            if pred_row
            else f"{run.target_date.isoformat()} {hour:02d}:00"
        )
        peak_hours.append(
            PeakHourExplanationOut(
                hour=hour,
                timestamp=ts_str,
                predicted_demand=pred_val,
                comparable_reference_demand=ref_val,
                difference_from_reference=diff,
                summary_text=group[0].summary_text,
                evidences=evidences,
            )
        )

    return ForecastExplanationsResponse(
        forecast_id=run.id,
        target_date=run.target_date,
        forecast_origin=origin_str,
        selected_model=selected_model,
        model_type=model_type,
        predicted_daily_total=run.predicted_daily_total,
        comparable_reference_total=run.comparable_reference_total,
        difference_from_reference=round(
            run.predicted_daily_total - run.comparable_reference_total, 2
        ),
        reconciliation_abs_error=run.reconciliation_abs_error,
        daily_summary_text=daily_summary,
        non_causal_disclaimer=disclaimer,
        daily_evidences=daily_evidences,
        peak_hours=peak_hours,
    )


def _domain_explanation_from_response(
    exp: ForecastExplanationsResponse,
) -> DailyForecastExplanation:
    return DailyForecastExplanation(
        forecast_date=exp.target_date.isoformat(),
        forecast_origin=exp.forecast_origin,
        selected_model=exp.selected_model,
        model_type=exp.model_type,
        predicted_daily_total=exp.predicted_daily_total,
        comparable_reference_total=exp.comparable_reference_total,
        difference_from_reference=exp.difference_from_reference,
        reconciliation_abs_error=exp.reconciliation_abs_error,
        daily_summary_text=exp.daily_summary_text,
        daily_evidences=[ExplanationEvidence(**ev.model_dump()) for ev in exp.daily_evidences],
        peak_hours=[
            PeakHourExplanation(
                hour=ph.hour,
                timestamp=ph.timestamp,
                predicted_demand=ph.predicted_demand,
                comparable_reference_demand=ph.comparable_reference_demand,
                difference_from_reference=ph.difference_from_reference,
                summary_text=ph.summary_text,
                evidences=[ExplanationEvidence(**ev.model_dump()) for ev in ph.evidences],
            )
            for ph in exp.peak_hours
        ],
        non_causal_disclaimer=exp.non_causal_disclaimer,
    )


class MobilityForecastService:
    """Application service coordinating database persistence and core ML domain modules."""

    def __init__(self, repository: ForecastRepository, database_dialect: str) -> None:
        self._repo = repository
        self._dialect = database_dialect

    def get_health(self) -> HealthResponse:
        connected = self._repo.check_connection()
        models = self._repo.list_models() if connected else []
        selected = next((m.model_key for m in models if m.is_selected), None)
        return HealthResponse(
            status="ok" if connected else "degraded",
            database_connected=connected,
            database_dialect=self._dialect,
            model_count=len(models),
            selected_model_key=selected,
        )

    def list_models(self) -> ModelCatalogResponse:
        models = self._repo.list_models()
        selected = next((m.model_key for m in models if m.is_selected), None)
        return ModelCatalogResponse(
            selected_model_key=selected,
            models=[ModelVersionOut.model_validate(m) for m in models],
        )

    def create_or_get_forecast(
        self, req: CreateForecastRequest
    ) -> tuple[ForecastDetailResponse, bool]:
        """Generate a 24-hour forecast and persist atomically, honoring idempotency keys."""
        model_meta = self._repo.get_model_by_key(req.model_key)
        if model_meta is None:
            raise InvalidForecastRequestError(f"Unknown model_key '{req.model_key}'.")

        idem_key = req.idempotency_key or _build_default_idempotency_key(req)
        existing = self._repo.get_forecast_by_idempotency_key(idem_key)
        if existing is not None:
            return self.get_forecast_detail(existing.id, deduplicated=True), True

        dataset = self._repo.get_default_dataset()
        if dataset is None:
            raise RuntimeError("Reference dataset metadata missing from database seed.")

        raw_df = _load_cached_hourly_dataframe()
        calibrator = _load_verified_calibrator()
        model = build_selectable_model(req.model_key, random_seed=DEFAULT_CONFIG.random_seed)
        pkg = create_forecast_package_for_day(
            full_df=raw_df,
            target_date=req.target_date.isoformat(),
            model=model,
            calibrator=calibrator,
            include_actuals=req.include_actuals,
        )

        persisted = self._repo.save_forecast_package(
            idempotency_key=idem_key,
            dataset_id=dataset.id,
            model_version_id=model_meta.id,
            feature_config=model_meta.feature_config_json,
            pkg=pkg,
            raw_df=raw_df if req.include_actuals else None,
        )
        detail = self.get_forecast_detail(
            persisted.id,
            deduplicated=False,
            reasons_override=pkg.reliability.reasons,
        )
        return detail, False

    def list_forecasts(
        self,
        *,
        target_date: date | None = None,
        model_key: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> ForecastListResponse:
        runs = self._repo.list_forecasts(
            target_date=target_date, model_key=model_key, limit=limit, offset=offset
        )
        items = [
            ForecastRunSummaryOut(
                forecast_id=r.id,
                idempotency_key=r.idempotency_key,
                target_date=r.target_date,
                forecast_origin=_ensure_utc(r.forecast_origin),
                model_key=r.model_version.model_key,
                model_type=r.model_version.model_type,
                model_version=r.model_version.version,
                dataset_name=r.dataset.name,
                predicted_daily_total=r.predicted_daily_total,
                comparable_reference_total=r.comparable_reference_total,
                reliability_level=r.reliability_level,
                is_unusual_day=r.is_unusual_day,
                status=r.status,
                created_at=_ensure_utc(r.created_at),
            )
            for r in runs
        ]
        return ForecastListResponse(
            total_returned=len(items), limit=limit, offset=offset, items=items
        )

    def get_forecast_detail(
        self,
        forecast_id: str,
        *,
        deduplicated: bool = False,
        reasons_override: list[str] | None = None,
    ) -> ForecastDetailResponse:
        run = self._repo.get_forecast_run(forecast_id)
        if run is None:
            raise ResourceNotFoundError(f"Forecast run '{forecast_id}' not found.")

        exp_rows = self._repo.get_explanations_for_run(forecast_id)
        exp_resp = _hydrate_explanations(run, exp_rows)
        actuals = self._repo.get_actuals_for_date(run.target_date)

        hourly_items = [
            HourlyPredictionOut(
                target_hour=p.target_hour,
                target_timestamp=_ensure_utc(p.target_timestamp),
                predicted_demand=p.predicted_demand,
                lower_80=p.lower_80,
                upper_80=p.upper_80,
                expected_abs_error=p.expected_abs_error,
                actual_demand=actuals.get(p.target_hour),
            )
            for p in sorted(run.hourly_predictions, key=lambda x: x.target_hour)
        ]

        reasons = reasons_override if reasons_override is not None else [run.operator_message]
        reliability = ReliabilityAssessmentOut(
            reliability_level=run.reliability_level,  # type: ignore[arg-type]
            is_unusual_day=run.is_unusual_day,
            operator_message=run.operator_message,
            calibration_empirical_coverage_80=run.calibration_coverage_80,
            reasons=reasons,
        )

        domain_rel = DayReliabilityAssessment(
            forecast_date=run.target_date.isoformat(),
            forecast_origin=exp_resp.forecast_origin,
            reliability_level=run.reliability_level,
            is_unusual_day=run.is_unusual_day,
            reasons=reasons,
            operator_message=run.operator_message,
            calibration_empirical_coverage_80=run.calibration_coverage_80,
            hourly_intervals=[
                HourlyUncertaintyInterval(
                    hour=h.target_hour,
                    lower_80=h.lower_80,
                    upper_80=h.upper_80,
                    expected_abs_error=h.expected_abs_error,
                )
                for h in hourly_items
            ],
        )
        preds_arr = np.array([h.predicted_demand for h in hourly_items], dtype=float)
        domain_rec = generate_operational_recommendations(
            predictions=preds_arr,
            explanation=_domain_explanation_from_response(exp_resp),
            reliability=domain_rel,
        )

        return ForecastDetailResponse(
            forecast_id=run.id,
            idempotency_key=run.idempotency_key,
            deduplicated=deduplicated,
            target_date=run.target_date,
            forecast_origin=_ensure_utc(run.forecast_origin),
            model_key=run.model_version.model_key,
            model_type=run.model_version.model_type,
            model_version=run.model_version.version,
            dataset_name=run.dataset.name,
            dataset_sha256=run.dataset.sha256,
            status=run.status,
            created_at=_ensure_utc(run.created_at),
            predicted_daily_total=run.predicted_daily_total,
            comparable_reference_total=run.comparable_reference_total,
            reconciliation_abs_error=run.reconciliation_abs_error,
            reliability=reliability,
            hourly_predictions=hourly_items,
            explanations=exp_resp,
            recommendation=OperationalRecommendationOut(
                forecast_date=domain_rec.forecast_date,
                selected_model=domain_rec.selected_model,
                peak_windows=domain_rec.peak_windows,
                preparation_windows=domain_rec.preparation_windows,
                redistribution_windows=domain_rec.redistribution_windows,
                action_items=domain_rec.action_items,
                scope_limitation=domain_rec.scope_limitation,
            ),
        )

    def get_explanations(self, forecast_id: str) -> ForecastExplanationsResponse:
        run = self._repo.get_forecast_run(forecast_id)
        if run is None:
            raise ResourceNotFoundError(f"Forecast run '{forecast_id}' not found.")
        exp_rows = self._repo.get_explanations_for_run(forecast_id)
        return _hydrate_explanations(run, exp_rows)

    def create_scenario(self, req: CreateScenarioRequest) -> ScenarioResponse:
        try:
            scenario = self._repo.create_planning_scenario(
                base_forecast_run_id=req.base_forecast_run_id,
                scenario_name=req.scenario_name,
                demand_multiplier=req.demand_multiplier,
                fleet_capacity=req.fleet_capacity,
                notes=req.notes,
            )
        except ValueError as exc:
            raise ResourceNotFoundError(str(exc)) from exc

        return ScenarioResponse(
            scenario_id=scenario.id,
            base_forecast_run_id=scenario.base_forecast_run_id,
            scenario_name=scenario.scenario_name,
            is_hypothetical=True,
            demand_multiplier=scenario.demand_multiplier,
            fleet_capacity=scenario.fleet_capacity,
            adjusted_daily_total=scenario.adjusted_daily_total,
            adjusted_peak_demand=scenario.adjusted_peak_demand,
            capacity_utilization_pct=scenario.capacity_utilization_pct,
            notes=scenario.notes,
            created_at=_ensure_utc(scenario.created_at),
        )

    def get_scenario(self, scenario_id: str) -> ScenarioResponse:
        scenario = self._repo.get_planning_scenario(scenario_id)
        if scenario is None:
            raise ResourceNotFoundError(f"Planning scenario '{scenario_id}' not found.")
        return ScenarioResponse(
            scenario_id=scenario.id,
            base_forecast_run_id=scenario.base_forecast_run_id,
            scenario_name=scenario.scenario_name,
            is_hypothetical=True,
            demand_multiplier=scenario.demand_multiplier,
            fleet_capacity=scenario.fleet_capacity,
            adjusted_daily_total=scenario.adjusted_daily_total,
            adjusted_peak_demand=scenario.adjusted_peak_demand,
            capacity_utilization_pct=scenario.capacity_utilization_pct,
            notes=scenario.notes,
            created_at=_ensure_utc(scenario.created_at),
        )
