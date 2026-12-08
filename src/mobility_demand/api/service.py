"""Service layer orchestrating forecasting, integrity checks, and repository persistence."""

from __future__ import annotations

from datetime import UTC, date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal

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
    OperationalReadinessOut,
    OperationalRecommendationOut,
    PeakBufferRecommendationOut,
    PeakHourExplanationOut,
    PerturbationCheckOut,
    PerturbationRequest,
    PerturbationValidationResponse,
    ReliabilityAssessmentOut,
    ScenarioListResponse,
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
from mobility_demand.explainability.validation import (
    _compute_group_shap_at_row,
    validate_histgbr_perturbations,
)
from mobility_demand.features.builder import build_features
from mobility_demand.features.contract import (
    FORBIDDEN_TARGET_OBSERVED_COLUMNS,
    LeakageError,
    get_forecast_origin,
)
from mobility_demand.forecasting.prediction_service import (
    build_selectable_model,
    create_forecast_package_for_day,
)
from mobility_demand.models.gradient_boosting import HistGBRForecaster
from mobility_demand.recommendations.operator_advisor import generate_operational_recommendations
from mobility_demand.uncertainty import ResidualCalibrator
from mobility_demand.uncertainty.calibrator import (
    DayReliabilityAssessment,
    HourlyUncertaintyInterval,
)

CALIBRATOR_ARTIFACT_SHA256 = "9bab0186b49417cab6f5162daad205f90d8ae407ea650c732522d1354f942804"


class ResourceNotFoundError(LookupError):
    """Raised when a requested model, forecast run, or scenario does not exist."""


class InvalidForecastRequestError(ValueError):
    """Raised when an invalid model key or out-of-range target date is requested."""


@lru_cache(maxsize=1)
def _load_cached_hourly_dataframe() -> pd.DataFrame:
    """Load and cache the verified hourly bike-sharing dataset."""
    return load_hourly_data()


@lru_cache(maxsize=18)
def _load_fitted_model_and_forecast(model_key: str, date_str: str):
    """Cache fitted origin-isolated model and baseline 24h forecast for <100ms warm What-If checks."""
    origin = get_forecast_origin(date_str)
    raw_df = _load_cached_hourly_dataframe().copy()
    raw_df["timestamp"] = pd.to_datetime(raw_df["timestamp"])
    history = raw_df[raw_df["timestamp"] <= origin].copy()
    history["cnt"] = history["cnt"].astype(float)
    model = build_selectable_model(model_key, random_seed=DEFAULT_CONFIG.random_seed)
    model.fit(history, origin)
    fc = model.predict_day(history, date_str, origin)
    return model, fc, history, origin


@lru_cache(maxsize=32)
def _load_cached_row_shap(model_key: str, date_str: str, row_idx: int) -> dict[str, float]:
    """Cache grouped TreeSHAP values for a baseline forecast hour."""
    model, fc, _history, _origin = _load_fitted_model_and_forecast(model_key, date_str)
    if not isinstance(model, HistGBRForecaster):
        return {}
    return _compute_group_shap_at_row(model, fc.metadata["features"].iloc[[row_idx]])


@lru_cache(maxsize=32)
def _load_cached_perturbation_suite(model_key: str, date_str: str, row_idx: int):
    """Cache the baseline HistGBR perturbation audit suite per (model, date, peak hour)."""
    model, fc, history, _origin = _load_fitted_model_and_forecast(model_key, date_str)
    if not isinstance(model, HistGBRForecaster):
        return None
    return validate_histgbr_perturbations(
        model,
        fc.metadata["features"],
        fc.timestamps,
        history=history,
        peak_row_idx=row_idx,
    )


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


@lru_cache(maxsize=6)
def _load_verified_calibrator_for_model(model_key: str) -> ResidualCalibrator:
    """Return the pre-test residual calibrator tailored to ``model_key`` when available."""
    primary = _load_verified_calibrator()
    if model_key == "hist_gradient_boosting":
        return primary
    model_cal_path = (
        DEFAULT_CONFIG.artifacts_dir / "evaluation" / "calibrators" / f"{model_key}.joblib"
    )
    if model_cal_path.exists():
        calibrator = joblib.load(model_cal_path)
        if isinstance(calibrator, ResidualCalibrator):
            return calibrator
    return primary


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
    ordered_peak_items = sorted(
        peak_groups.items(),
        key=lambda kv: (
            kv[1][0].peak_rank if kv[1][0].peak_rank is not None else 99,
            kv[0],
        ),
    )
    for hour, group in ordered_peak_items:
        pred_row = hourly_by_hour.get(hour)
        first_rec = group[0]
        pred_val = (
            float(first_rec.peak_predicted_demand)
            if first_rec.peak_predicted_demand is not None
            else (float(pred_row.predicted_demand) if pred_row else 0.0)
        )
        evidences = [
            _record_to_evidence_out(r, selected_model=selected_model, target_date=run.target_date)
            for r in group
        ]
        # Read persisted comparable historical baseline & difference directly (EX-01 fix);
        # never reconstruct historical reference by subtracting SHAP attributions.
        ref_val = (
            float(first_rec.comparable_reference_demand)
            if first_rec.comparable_reference_demand is not None
            else 0.0
        )
        diff = (
            float(first_rec.difference_from_reference)
            if first_rec.difference_from_reference is not None
            else round(pred_val - ref_val, 2)
        )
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
                summary_text=first_rec.summary_text,
                evidences=evidences,
            )
        )

    daily_diff = (
        float(run.difference_from_reference)
        if run.difference_from_reference is not None
        else round(run.predicted_daily_total - run.comparable_reference_total, 2)
    )
    return ForecastExplanationsResponse(
        forecast_id=run.id,
        target_date=run.target_date,
        forecast_origin=origin_str,
        selected_model=selected_model,
        model_type=model_type,
        predicted_daily_total=run.predicted_daily_total,
        comparable_reference_total=run.comparable_reference_total,
        difference_from_reference=daily_diff,
        model_expected_daily_baseline=run.model_expected_daily_baseline,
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
        model_expected_daily_baseline=exp.model_expected_daily_baseline,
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
        calibrator = _load_verified_calibrator_for_model(req.model_key)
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

        stored_reasons = list(run.reliability_reasons_json or [])
        reasons = (
            reasons_override
            if reasons_override is not None
            else (
                stored_reasons
                if stored_reasons
                else ([run.operator_message] if run.is_unusual_day else [])
            )
        )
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
            difference_from_reference=exp_resp.difference_from_reference,
            model_expected_daily_baseline=run.model_expected_daily_baseline,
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
                readiness=(
                    OperationalReadinessOut(**domain_rec.readiness.model_dump())
                    if domain_rec.readiness is not None
                    else None
                ),
                peak_buffers=[
                    PeakBufferRecommendationOut(**pb.model_dump()) for pb in domain_rec.peak_buffers
                ],
                buffer_heuristic_disclaimer=domain_rec.buffer_heuristic_disclaimer,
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

    def list_scenarios(
        self, *, base_forecast_run_id: str | None = None, limit: int = 20
    ) -> ScenarioListResponse:
        rows = self._repo.list_planning_scenarios(
            base_forecast_run_id=base_forecast_run_id, limit=limit
        )
        items = [
            ScenarioResponse(
                scenario_id=s.id,
                base_forecast_run_id=s.base_forecast_run_id,
                scenario_name=s.scenario_name,
                is_hypothetical=True,
                demand_multiplier=s.demand_multiplier,
                fleet_capacity=s.fleet_capacity,
                adjusted_daily_total=s.adjusted_daily_total,
                adjusted_peak_demand=s.adjusted_peak_demand,
                capacity_utilization_pct=s.capacity_utilization_pct,
                notes=s.notes,
                created_at=_ensure_utc(s.created_at),
            )
            for s in rows
        ]
        return ScenarioListResponse(total_returned=len(items), items=items)

    def run_perturbations(
        self, forecast_id: str, req: PerturbationRequest
    ) -> PerturbationValidationResponse:
        """Execute model-specific counterfactual perturbations strictly on pre-origin history."""
        factor_norm = req.factor.strip().lower()
        forbidden = FORBIDDEN_TARGET_OBSERVED_COLUMNS | {
            "actual_demand",
            "target_weather",
            "target_cnt",
        }
        if factor_norm in forbidden:
            raise LeakageError(
                f"Perturbing '{req.factor}' is forbidden: target-day weather and observed demand "
                "are unavailable at the (D-1) 23:00 forecast origin."
            )
        allowed_factors = {
            "lag_168h",
            "same_hour_last_week",
            "recent_7d_mean",
            "coherent_momentum",
            "holiday",
            "suite",
        }
        if factor_norm not in allowed_factors:
            raise InvalidForecastRequestError(
                f"Unsupported perturbation factor '{req.factor}'. "
                f"Choose one of: {', '.join(sorted(allowed_factors))}."
            )

        run = self._repo.get_forecast_run(forecast_id)
        if run is None:
            raise ResourceNotFoundError(f"Forecast run '{forecast_id}' not found.")

        model_key = run.model_version.model_key
        model_type = run.model_version.model_type
        date_str = run.target_date.isoformat()
        model, fc, history, origin = _load_fitted_model_and_forecast(model_key, date_str)
        orig_24h = [round(float(x), 1) for x in fc.predictions]
        orig_daily_total = round(float(sum(orig_24h)), 1)
        sched_override = req.schedule_override

        target_hour = (
            int(req.target_hour)
            if req.target_hour is not None
            else int(fc.timestamps[int(np.argmax(fc.predictions))].hour)
        )
        hour_matches = [i for i, ts in enumerate(fc.timestamps) if int(ts.hour) == target_hour]
        row_idx = hour_matches[0] if hour_matches else int(np.argmax(fc.predictions))
        peak_ts = pd.Timestamp(fc.timestamps[row_idx])
        ts_str = peak_ts.strftime("%Y-%m-%d %H:%M")
        orig_pred = float(fc.predictions[row_idx])
        scale = 1.0 + (float(req.shift_pct) / 100.0)
        shap_map: dict[str, float] = _load_cached_row_shap(model_key, date_str, row_idx)

        def _cite_and_agreement(
            *,
            factor_key: str,
            human_label: str,
            shap_key: str | None,
            delta: float,
            expected_dir: Literal["increase", "decrease", "indeterminate"],
            observed_dir: Literal["increase", "decrease", "no_change"],
            status: Literal["PASS", "FAIL", "INCONCLUSIVE", "INVALID_TEST"],
        ) -> tuple[float | None, str, str]:
            shap_val = (
                round(float(shap_map.get(shap_key, 0.0)), 2)
                if isinstance(model, HistGBRForecaster) and shap_key is not None
                else None
            )
            if isinstance(model, HistGBRForecaster) and shap_val is not None:
                cited = f"{human_label} (Peak hour {target_hour:02d}:00 TreeSHAP = {shap_val:+.1f})"
            elif model_key == "seasonal_naive_weekly":
                cited = (
                    f"{human_label} (Direct t-168h lookup rule)"
                    if factor_key == "lag_168h"
                    else f"{human_label} (Not modeled by seasonal naive lookup)"
                )
            else:
                cited = (
                    f"{human_label} (MSTL+ARIMA historical decomposition)"
                    if factor_key != "holiday"
                    else f"{human_label} (Univariate MSTL+ARIMA lacks holiday flag)"
                )

            if status == "PASS":
                agree = (
                    f"Agrees with explanation: observed prediction change ({delta:+.1f}) aligns "
                    f"with the expected '{observed_dir}' sensitivity for {human_label}."
                )
            elif status == "FAIL":
                agree = (
                    f"Disagrees with explanation: observed change ({delta:+.1f}, '{observed_dir}') "
                    f"runs opposite to expected '{expected_dir}' sensitivity across correlated tree splits."
                )
            elif status == "INVALID_TEST":
                agree = (
                    "Invalid counterfactual test: isolated feature edit leaves derived rolling "
                    "trend columns inconsistent."
                )
            else:
                agree = (
                    f"Inconclusive ({delta:+.1f} change): prediction sat in a flat tree leaf plateau "
                    "or tested a covariate outside this model's structure."
                )
            return shap_val, cited, agree

        def _expected_dir_for_shift(
            pct: float,
        ) -> Literal["increase", "decrease", "indeterminate"]:
            if abs(pct) < 1e-6:
                return "indeterminate"
            return "increase" if pct > 0 else "decrease"

        def _classify(
            delta: float,
            expected_dir: Literal["increase", "decrease", "indeterminate"],
            *,
            inconclusive_reason: str | None = None,
        ) -> tuple[
            Literal["increase", "decrease", "no_change"],
            Literal["PASS", "FAIL", "INCONCLUSIVE", "INVALID_TEST"],
            bool,
        ]:
            obs: Literal["increase", "decrease", "no_change"]
            if delta > 0.5:
                obs = "increase"
            elif delta < -0.5:
                obs = "decrease"
            else:
                obs = "no_change"
            if (
                expected_dir == "indeterminate"
                or inconclusive_reason is not None
                or obs == "no_change"
            ):
                return obs, "INCONCLUSIVE", True
            return obs, ("PASS" if obs == expected_dir else "FAIL"), False

        def _apply_schedule_override(feats_df: pd.DataFrame) -> pd.DataFrame:
            out = feats_df.copy()
            if sched_override == "simulate_holiday":
                if "holiday" in out.columns:
                    out["holiday"] = 1.0
                if "workingday" in out.columns:
                    out["workingday"] = 0.0
            elif sched_override == "simulate_workday":
                if "holiday" in out.columns:
                    out["holiday"] = 0.0
                if "workingday" in out.columns:
                    out["workingday"] = 1.0
                if "is_weekend" in out.columns:
                    out["is_weekend"] = 0.0
            return out

        def _predict_24h_from_history(mut_hist: pd.DataFrame) -> list[float]:
            if isinstance(model, HistGBRForecaster):
                rebuilt24 = build_features(
                    history=mut_hist,
                    target_timestamps=fc.timestamps,
                    forecast_origin=origin,
                    config=model.feature_config,
                ).features
                rebuilt24 = _apply_schedule_override(rebuilt24)
                assert model.estimator is not None
                arr24 = np.clip(model.estimator.predict(rebuilt24), 0.0, None)
                return [round(float(x), 1) for x in arr24]
            if mut_hist is history or (abs(req.shift_pct) < 1e-6 and factor_norm != "lag_168h"):
                return list(orig_24h)
            mut_m = build_selectable_model(model_key, random_seed=DEFAULT_CONFIG.random_seed)
            mut_m.fit(mut_hist, origin)
            mut_fc24 = mut_m.predict_day(mut_hist, date_str, origin)
            return [round(float(x), 1) for x in mut_fc24.predictions]

        pert_24h: list[float] = list(orig_24h)

        # Compute model-specific live counterfactual probe for the requested perturbation
        if factor_norm == "coherent_momentum":
            win_mask = history["timestamp"] >= (origin - pd.Timedelta(days=35))
            orig_val = float(history.loc[win_mask, "cnt"].mean()) if win_mask.any() else 0.0
            mut_hist = history.copy()
            if win_mask.any() and abs(req.shift_pct) > 1e-6:
                mut_hist.loc[win_mask, "cnt"] = np.maximum(
                    1.0, mut_hist.loc[win_mask, "cnt"] * scale
                )
            pert_val = float(mut_hist.loc[win_mask, "cnt"].mean()) if win_mask.any() else 0.0
            pert_24h = _predict_24h_from_history(mut_hist)
            new_pred = float(pert_24h[row_idx])
            delta = new_pred - orig_pred
            if abs(req.shift_pct) < 1e-9 and sched_override != "keep":
                if isinstance(model, HistGBRForecaster):
                    exp_dir = "decrease" if sched_override == "simulate_holiday" else "increase"
                    obs_dir, status, inconc = _classify(delta, exp_dir)
                else:
                    exp_dir = "indeterminate"
                    obs_dir, status, inconc = _classify(
                        delta, exp_dir, inconclusive_reason="Model ignores calendar overrides"
                    )
                cite_factor_key = "holiday"
                cite_human_label = "Day of week and holiday schedule"
                cite_shap_key = "day_type_calendar"
                probe_human_label = "Day of week and holiday schedule"
            else:
                exp_dir = _expected_dir_for_shift(req.shift_pct)
                obs_dir, status, inconc = _classify(delta, exp_dir)
                cite_factor_key = "recent_7d_mean"
                cite_human_label = "Pre-origin ridership momentum and historical demand"
                cite_shap_key = "recent_demand"
                probe_human_label = "Pre-origin ridership momentum and historical demand"

            shap_val, cited, agree = _cite_and_agreement(
                factor_key=cite_factor_key,
                human_label=cite_human_label,
                shap_key=cite_shap_key,
                delta=delta,
                expected_dir=exp_dir,
                observed_dir=obs_dir,
                status=status,
            )
            live_probe = PerturbationCheckOut(
                check_name=f"Coherent ridership momentum ({req.shift_pct:+.0f}%, schedule={sched_override})",
                factor_key=cite_factor_key
                if abs(req.shift_pct) < 1e-9 and sched_override != "keep"
                else "coherent_momentum",
                human_label=probe_human_label,
                selected_model=model_key,
                forecast_date=date_str,
                target_timestamp=ts_str,
                perturbation_mode="history_consistent",
                original_value=round(orig_val, 1),
                perturbed_value=round(pert_val, 1),
                original_prediction=round(orig_pred, 1),
                new_prediction=round(new_pred, 1),
                prediction_delta=round(delta, 1),
                original_shap_contribution=shap_val,
                expected_direction=exp_dir,
                observed_direction=obs_dir,
                is_realistic=True,
                interaction_inconclusive=inconc,
                status=status,
                passed=(status == "PASS"),
                interpretation=(
                    f"[{status}] Scaled 35-day pre-origin ridership momentum from {orig_val:.1f} to "
                    f"{pert_val:.1f} ({req.shift_pct:+.0f}%) with schedule='{sched_override}'; "
                    f"peak shifted {delta:+.1f} ({orig_pred:.1f} -> {new_pred:.1f})."
                ),
                cited_explanation_factor=cited,
                agreement_with_explanation=agree,
            )
        elif factor_norm in {"lag_168h", "same_hour_last_week", "suite"}:
            t_168 = peak_ts - pd.Timedelta(hours=168)
            mask_168 = history["timestamp"] == t_168
            if not mask_168.any():
                shap_val, cited, agree = _cite_and_agreement(
                    factor_key="lag_168h",
                    human_label="Demand at this hour seven days earlier",
                    shap_key="weekly_pattern",
                    delta=0.0,
                    expected_dir="indeterminate",
                    observed_dir="no_change",
                    status="INCONCLUSIVE",
                )
                live_probe = PerturbationCheckOut(
                    check_name="Previous-week same-hour perturbation (live)",
                    factor_key="lag_168h",
                    human_label="Demand at this hour seven days earlier",
                    selected_model=model_key,
                    forecast_date=date_str,
                    target_timestamp=ts_str,
                    perturbation_mode="history_consistent",
                    original_value=0.0,
                    perturbed_value=0.0,
                    original_prediction=round(orig_pred, 1),
                    new_prediction=round(orig_pred, 1),
                    prediction_delta=0.0,
                    original_shap_contribution=shap_val,
                    expected_direction="indeterminate",
                    observed_direction="no_change",
                    is_realistic=True,
                    interaction_inconclusive=True,
                    status="INCONCLUSIVE",
                    passed=False,
                    interpretation=(
                        f"[INCONCLUSIVE] Timestamp {t_168} is a documented historical UCI gap prior to "
                        "forecast origin; direct weekly anchor perturbation cannot be evaluated cleanly."
                    ),
                    cited_explanation_factor=cited,
                    agreement_with_explanation=agree,
                )
            else:
                orig_val = float(history.loc[mask_168, "cnt"].iloc[0])
                pert_val = max(1.0, orig_val * scale)
                mut_hist = history.copy()
                mut_hist.loc[mask_168, "cnt"] = pert_val
                pert_24h = _predict_24h_from_history(mut_hist)
                new_pred = float(pert_24h[row_idx])

                delta = new_pred - orig_pred
                exp_dir = _expected_dir_for_shift(req.shift_pct)
                obs_dir, status, inconc = _classify(delta, exp_dir)
                shap_val, cited, agree = _cite_and_agreement(
                    factor_key="lag_168h",
                    human_label="Demand at this hour seven days earlier",
                    shap_key="weekly_pattern",
                    delta=delta,
                    expected_dir=exp_dir,
                    observed_dir=obs_dir,
                    status=status,
                )
                live_probe = PerturbationCheckOut(
                    check_name=f"Previous-week same-hour shift ({req.shift_pct:+.0f}%)",
                    factor_key="lag_168h",
                    human_label="Demand at this hour seven days earlier",
                    selected_model=model_key,
                    forecast_date=date_str,
                    target_timestamp=ts_str,
                    perturbation_mode="history_consistent",
                    original_value=round(orig_val, 1),
                    perturbed_value=round(pert_val, 1),
                    original_prediction=round(orig_pred, 1),
                    new_prediction=round(new_pred, 1),
                    prediction_delta=round(delta, 1),
                    original_shap_contribution=shap_val,
                    expected_direction=exp_dir,
                    observed_direction=obs_dir,
                    is_realistic=True,
                    interaction_inconclusive=inconc,
                    status=status,
                    passed=(status == "PASS"),
                    interpretation=(
                        f"[{status}] Shifted pre-origin t-168h demand ({t_168.strftime('%Y-%m-%d %H:%M')}) "
                        f"from {orig_val:.1f} to {pert_val:.1f} ({req.shift_pct:+.0f}%); "
                        f"prediction changed by {delta:+.1f} ({orig_pred:.1f} -> {new_pred:.1f})."
                    ),
                    cited_explanation_factor=cited,
                    agreement_with_explanation=agree,
                )
        elif factor_norm == "recent_7d_mean":
            mask_7d = history["timestamp"] >= (origin - pd.Timedelta(hours=167))
            orig_val = float(history.loc[mask_7d, "cnt"].mean()) if mask_7d.any() else 0.0
            mut_hist = history.copy()
            mut_hist.loc[mask_7d, "cnt"] = np.maximum(1.0, mut_hist.loc[mask_7d, "cnt"] * scale)
            pert_val = float(mut_hist.loc[mask_7d, "cnt"].mean()) if mask_7d.any() else 0.0
            pert_24h = _predict_24h_from_history(mut_hist)
            new_pred = float(pert_24h[row_idx])

            delta = new_pred - orig_pred
            exp_dir = _expected_dir_for_shift(req.shift_pct)
            obs_dir, status, inconc = _classify(delta, exp_dir)
            shap_val, cited, agree = _cite_and_agreement(
                factor_key="recent_7d_mean",
                human_label="Trailing 7-day average demand",
                shap_key="recent_demand",
                delta=delta,
                expected_dir=exp_dir,
                observed_dir=obs_dir,
                status=status,
            )
            live_probe = PerturbationCheckOut(
                check_name=f"Trailing 7-day demand shift ({req.shift_pct:+.0f}%)",
                factor_key="recent_7d_mean",
                human_label="Trailing 7-day average demand",
                selected_model=model_key,
                forecast_date=date_str,
                target_timestamp=ts_str,
                perturbation_mode="history_consistent",
                original_value=round(orig_val, 1),
                perturbed_value=round(pert_val, 1),
                original_prediction=round(orig_pred, 1),
                new_prediction=round(new_pred, 1),
                prediction_delta=round(delta, 1),
                original_shap_contribution=shap_val,
                expected_direction=exp_dir,
                observed_direction=obs_dir,
                is_realistic=True,
                interaction_inconclusive=inconc,
                status=status,
                passed=(status == "PASS"),
                interpretation=(
                    f"[{status}] Scaled trailing 7-day pre-origin mean from {orig_val:.1f} to {pert_val:.1f}; "
                    f"prediction shifted by {delta:+.1f} ({orig_pred:.1f} -> {new_pred:.1f})."
                ),
                cited_explanation_factor=cited,
                agreement_with_explanation=agree,
            )
        else:
            # factor_norm == "holiday"
            if isinstance(model, HistGBRForecaster):
                feats24: pd.DataFrame = fc.metadata["features"].copy()
                orig_hol = float(feats24["holiday"].iloc[row_idx])
                if sched_override == "simulate_holiday":
                    pert_hol = 1.0
                    feats24["holiday"] = 1.0
                    feats24["workingday"] = 0.0
                elif sched_override == "simulate_workday":
                    pert_hol = 0.0
                    feats24["holiday"] = 0.0
                    feats24["workingday"] = 1.0
                    if "is_weekend" in feats24.columns:
                        feats24["is_weekend"] = 0.0
                else:
                    pert_hol = 0.0 if orig_hol >= 0.5 else 1.0
                    feats24["holiday"] = pert_hol
                    if pert_hol == 1.0:
                        feats24["workingday"] = 0.0
                assert model.estimator is not None
                arr24 = np.clip(model.estimator.predict(feats24), 0.0, None)
                pert_24h = [round(float(x), 1) for x in arr24]
                new_pred = float(pert_24h[row_idx])
                delta = new_pred - orig_pred
                exp_dir: Literal["increase", "decrease", "indeterminate"] = (
                    "decrease" if pert_hol == 1.0 else "increase"
                )
                obs_dir, status, inconc = _classify(delta, exp_dir)
                note = "Synthetic calendar holiday flag toggle cleanly evaluated via HistGBR."
            else:
                orig_hol = 0.0
                pert_hol = 1.0
                new_pred = orig_pred
                delta = 0.0
                exp_dir = "indeterminate"
                obs_dir, status, inconc = _classify(
                    delta,
                    exp_dir,
                    inconclusive_reason="Model lacks holiday features",
                )
                note = (
                    f"{model_key} does not use explicit holiday indicators; "
                    "prediction stays unchanged (`INCONCLUSIVE`)."
                )

            shap_val, cited, agree = _cite_and_agreement(
                factor_key="holiday",
                human_label="Public holiday schedule flag",
                shap_key="day_type_calendar",
                delta=delta,
                expected_dir=exp_dir,
                observed_dir=obs_dir,
                status=status,
            )
            live_probe = PerturbationCheckOut(
                check_name="Holiday calendar counterfactual toggle",
                factor_key="holiday",
                human_label="Public holiday schedule flag",
                selected_model=model_key,
                forecast_date=date_str,
                target_timestamp=ts_str,
                perturbation_mode="calendar_counterfactual",
                original_value=orig_hol,
                perturbed_value=pert_hol,
                original_prediction=round(orig_pred, 1),
                new_prediction=round(new_pred, 1),
                prediction_delta=round(delta, 1),
                original_shap_contribution=shap_val,
                expected_direction=exp_dir,
                observed_direction=obs_dir,
                is_realistic=True,
                interaction_inconclusive=inconc,
                status=status,
                passed=(status == "PASS"),
                is_synthetic_combination=True,
                interpretation=f"[{status}] {note} Delta={delta:+.1f} ({orig_pred:.1f} -> {new_pred:.1f}).",
                cited_explanation_factor=cited,
                agreement_with_explanation=agree,
            )

        # Build full model-specific audit checks list (cached per model/date/hour)
        if isinstance(model, HistGBRForecaster):
            suite = _load_cached_perturbation_suite(model_key, date_str, row_idx)
            assert suite is not None
            results = []
            for r in suite.results:
                _, item_cited, item_agree = _cite_and_agreement(
                    factor_key=r.factor_key,
                    human_label=r.human_label,
                    shap_key=None,
                    delta=r.prediction_delta,
                    expected_dir=r.expected_direction,
                    observed_dir=r.observed_direction,
                    status=r.status,
                )
                item_cited = (
                    f"{r.human_label} (Peak TreeSHAP = {r.original_shap_contribution:+.1f})"
                )
                results.append(
                    PerturbationCheckOut(
                        **r.model_dump(),
                        cited_explanation_factor=item_cited,
                        agreement_with_explanation=item_agree,
                    )
                )
            limitation = (
                "HistGBR evaluations combine local TreeSHAP with history-consistent feature rebuilds. "
                "Non-monotonic tree splits across correlated lags may cause valid regime shifts to FAIL "
                "or fall within a leaf plateau (INCONCLUSIVE)."
            )
        else:
            hol_check = PerturbationCheckOut(
                check_name="Holiday calendar insensitivity check (model fidelity)",
                factor_key="holiday",
                human_label="Public holiday schedule flag",
                selected_model=model_key,
                forecast_date=date_str,
                target_timestamp=ts_str,
                perturbation_mode="calendar_counterfactual",
                original_value=0.0,
                perturbed_value=1.0,
                original_prediction=round(orig_pred, 1),
                new_prediction=round(orig_pred, 1),
                prediction_delta=0.0,
                original_shap_contribution=None,
                expected_direction="indeterminate",
                observed_direction="no_change",
                is_realistic=True,
                interaction_inconclusive=True,
                status="INCONCLUSIVE",
                passed=False,
                is_synthetic_combination=True,
                interpretation=(
                    f"[INCONCLUSIVE] {model_key} uses historical series only and does not encode "
                    "calendar holiday flags; holiday toggles leave predictions unchanged."
                ),
            )
            results = (
                [live_probe, hol_check] if live_probe.factor_key != "holiday" else [live_probe]
            )
            limitation = (
                f"{model_key} relies strictly on historical demand ({model_type}); "
                "calendar holiday covariates are outside the model structure and flagged honestly as INCONCLUSIVE."
            )

        total = len(results)
        passed_cnt = sum(1 for r in results if r.status == "PASS")
        failed_cnt = sum(1 for r in results if r.status == "FAIL")
        inc_cnt = sum(1 for r in results if r.status == "INCONCLUSIVE")
        inv_cnt = sum(1 for r in results if r.status == "INVALID_TEST")
        conclusive = passed_cnt + failed_cnt

        pert_daily_total = round(float(sum(pert_24h)), 1)
        return PerturbationValidationResponse(
            forecast_id=forecast_id,
            forecast_date=date_str,
            model_key=model_key,
            model_type=model_type,
            target_hour=target_hour,
            requested_factor=factor_norm,
            shift_pct=float(req.shift_pct),
            schedule_override=sched_override,
            original_daily_total=orig_daily_total,
            perturbed_daily_total=pert_daily_total,
            daily_delta=round(pert_daily_total - orig_daily_total, 1),
            original_24h=orig_24h,
            perturbed_24h=pert_24h,
            live_probe=live_probe,
            total_checks=total,
            passed_checks=passed_cnt,
            failed_checks=failed_cnt,
            inconclusive_checks=inc_cnt,
            invalid_test_checks=inv_cnt,
            valid_conclusive_pass_rate=round(passed_cnt / conclusive, 4) if conclusive > 0 else 0.0,
            overall_pass_rate=round(passed_cnt / total, 4) if total > 0 else 0.0,
            results=results,
            limitation_note=limitation,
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
