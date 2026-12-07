"""Pydantic v2 request and response schemas for the Mobility Demand FastAPI backend."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """Service health and operational database readiness status."""

    status: Literal["ok", "degraded"]
    service: str = "mobility-demand-api"
    database_connected: bool
    database_dialect: str
    model_count: int
    selected_model_key: str | None = None
    forecast_origin_contract: str = "(D-1) 23:00"


class ModelVersionOut(BaseModel):
    """Registered forecasting model metadata matching the reference benchmark table."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    model_key: str
    model_type: str
    version: str
    artifact_uri: str | None = None
    artifact_sha256: str | None = None
    hyperparameters_json: dict[str, Any] = Field(default_factory=dict)
    feature_config_json: dict[str, Any] = Field(default_factory=dict)
    holdout_mae: float | None = None
    holdout_rmse: float | None = None
    is_selected: bool


class ModelCatalogResponse(BaseModel):
    """List of available forecasting models and currently selected best model."""

    selected_model_key: str | None
    models: list[ModelVersionOut]


class CreateForecastRequest(BaseModel):
    """Request payload to generate and persist a 24-hour forecast from origin (D-1) 23:00."""

    target_date: date = Field(..., description="Target forecast date (YYYY-MM-DD).")
    model_key: str = Field(
        default="hist_gradient_boosting",
        description="Registered model key to run.",
        min_length=1,
        max_length=100,
    )
    include_actuals: bool = Field(
        default=True,
        description="Attach ground-truth hourly counts when target_date falls in historical records.",
    )
    idempotency_key: str | None = Field(
        default=None,
        description="Optional client idempotency key; defaults to deterministic date/model key.",
        max_length=128,
    )


class HourlyPredictionOut(BaseModel):
    """Single hourly demand prediction with calibrated 80% uncertainty interval."""

    target_hour: int = Field(..., ge=0, le=23)
    target_timestamp: datetime
    predicted_demand: float = Field(..., ge=0.0)
    lower_80: float
    upper_80: float
    expected_abs_error: float = Field(..., ge=0.0)
    actual_demand: float | None = None


class ReliabilityAssessmentOut(BaseModel):
    """Out-of-sample calibrated reliability and anomaly check for the target day."""

    reliability_level: Literal["Normal", "Elevated Uncertainty", "High Uncertainty"]
    is_unusual_day: bool
    operator_message: str
    calibration_empirical_coverage_80: float
    reasons: list[str] = Field(default_factory=list)


class ExplanationEvidenceOut(BaseModel):
    """Structured attribution factor using strictly historical pre-origin features."""

    factor: str
    human_label: str
    direction: Literal["increases", "decreases", "neutral"]
    contribution_estimate: float
    reference_value: float
    selected_model: str
    prediction_context: str
    forecast_time_availability: str
    evidence_method: str
    reliability_limitation: str


class PeakHourExplanationOut(BaseModel):
    """Peak-hour localized narrative and driver attributions."""

    hour: int = Field(..., ge=0, le=23)
    timestamp: str
    predicted_demand: float
    comparable_reference_demand: float
    difference_from_reference: float
    summary_text: str
    evidences: list[ExplanationEvidenceOut] = Field(default_factory=list)


class ForecastExplanationsResponse(BaseModel):
    """Non-causal explanation payload for daily and peak-hour forecast behavior."""

    forecast_id: str
    target_date: date
    forecast_origin: str
    selected_model: str
    model_type: str
    predicted_daily_total: float
    comparable_reference_total: float
    difference_from_reference: float
    model_expected_daily_baseline: float | None = None
    reconciliation_abs_error: float | None = None
    daily_summary_text: str
    non_causal_disclaimer: str
    daily_evidences: list[ExplanationEvidenceOut] = Field(default_factory=list)
    peak_hours: list[PeakHourExplanationOut] = Field(default_factory=list)


class OperationalReadinessOut(BaseModel):
    """VerifyMe dispatch readiness assessment grounded in pre-test calibration."""

    status: Literal["AUTO-DISPATCH READY", "HUMAN DISPATCH REVIEW REQUIRED"]
    reason: str
    warning: str
    recommended_action: str
    mean_interval_width: float
    calibrated_baseline_width: float


class PeakBufferRecommendationOut(BaseModel):
    """Aggregate upside tail buffer around a top-3 predicted peak hour."""

    rank: int
    hour: int
    hour_window: str
    expected_rentals: float
    q10_lower: float
    q90_upper: float
    upper_buffer: float
    suggested_preparation: str


class OperationalRecommendationOut(BaseModel):
    """Actionable city-wide operator guidance derived from hourly peaks and uncertainty."""

    forecast_date: str
    selected_model: str
    peak_windows: list[str] = Field(default_factory=list)
    preparation_windows: list[str] = Field(default_factory=list)
    redistribution_windows: list[str] = Field(default_factory=list)
    action_items: list[str] = Field(default_factory=list)
    readiness: OperationalReadinessOut | None = None
    peak_buffers: list[PeakBufferRecommendationOut] = Field(default_factory=list)
    buffer_heuristic_disclaimer: str = ""
    scope_limitation: str


class ForecastRunSummaryOut(BaseModel):
    """Compact summary record returned by forecast run listing endpoints."""

    forecast_id: str
    idempotency_key: str
    target_date: date
    forecast_origin: datetime
    model_key: str
    model_type: str
    model_version: str
    dataset_name: str
    predicted_daily_total: float
    comparable_reference_total: float
    reliability_level: str
    is_unusual_day: bool
    status: str
    created_at: datetime


class ForecastDetailResponse(BaseModel):
    """Full persisted forecast package including predictions, uncertainty, explanations, advice."""

    forecast_id: str
    idempotency_key: str
    deduplicated: bool = False
    target_date: date
    forecast_origin: datetime
    model_key: str
    model_type: str
    model_version: str
    dataset_name: str
    dataset_sha256: str
    status: str
    created_at: datetime
    predicted_daily_total: float
    comparable_reference_total: float
    difference_from_reference: float
    model_expected_daily_baseline: float | None = None
    reconciliation_abs_error: float | None = None
    reliability: ReliabilityAssessmentOut
    hourly_predictions: list[HourlyPredictionOut]
    explanations: ForecastExplanationsResponse
    recommendation: OperationalRecommendationOut


class ForecastListResponse(BaseModel):
    """Paginated list of persisted forecast runs."""

    total_returned: int
    limit: int
    offset: int
    items: list[ForecastRunSummaryOut]


class CreateScenarioRequest(BaseModel):
    """Hypothetical planning scenario parameters anchored to a persisted forecast run."""

    base_forecast_run_id: str = Field(..., min_length=1, max_length=64)
    scenario_name: str = Field(..., min_length=1, max_length=120)
    demand_multiplier: float = Field(
        default=1.0,
        gt=0.0,
        le=5.0,
        description="Hypothetical scalar demand shock multiplier in (0, 5.0].",
    )
    fleet_capacity: int = Field(
        ...,
        gt=0,
        le=500_000,
        description="Available city-wide active bikes/docks for capacity stress testing.",
    )
    notes: str = Field(default="", max_length=500)


class ScenarioResponse(BaseModel):
    """Persisted hypothetical capacity planning scenario (explicitly non-forecast)."""

    scenario_id: str
    base_forecast_run_id: str
    scenario_name: str
    is_hypothetical: Literal[True] = True
    demand_multiplier: float
    fleet_capacity: int
    adjusted_daily_total: float
    adjusted_peak_demand: float
    capacity_utilization_pct: float
    notes: str
    created_at: datetime
    disclaimer: str = (
        "Hypothetical capacity stress test only; does not alter official forecasts or actual data."
    )


class ScenarioListResponse(BaseModel):
    """Recent persisted hypothetical planning scenarios."""

    total_returned: int
    items: list[ScenarioResponse]


class PerturbationRequest(BaseModel):
    """History-consistent perturbation test parameters evaluated via FastAPI."""

    factor: str = Field(
        default="lag_168h",
        min_length=1,
        max_length=64,
        description=(
            "Origin-safe factor to perturb ('lag_168h', 'recent_7d_mean', "
            "'coherent_momentum', 'holiday', or 'suite'). "
            "Target-day weather and demand columns are rejected with HTTP 422."
        ),
    )
    shift_pct: float = Field(
        default=25.0,
        ge=-90.0,
        le=200.0,
        description="Percentage shift applied cleanly to pre-origin historical demand.",
    )
    target_hour: int | None = Field(
        default=None,
        ge=0,
        le=23,
        description="Target hour (0-23); defaults to the run's top predicted peak hour.",
    )
    schedule_override: Literal["keep", "simulate_holiday", "simulate_workday"] = Field(
        default="keep",
        description="Optional known-ahead calendar override for live What-If faithfulness checks.",
    )


class PerturbationCheckOut(BaseModel):
    """Single model-specific counterfactual sensitivity audit record."""

    check_name: str
    factor_key: str
    human_label: str
    selected_model: str
    forecast_date: str
    target_timestamp: str
    perturbation_mode: str
    original_value: float
    perturbed_value: float
    original_prediction: float
    new_prediction: float
    prediction_delta: float
    original_shap_contribution: float | None = None
    expected_direction: Literal["increase", "decrease", "indeterminate"]
    observed_direction: Literal["increase", "decrease", "no_change"]
    is_realistic: bool
    interaction_inconclusive: bool
    status: Literal["PASS", "FAIL", "INCONCLUSIVE", "INVALID_TEST"]
    passed: bool
    is_synthetic_combination: bool = False
    interpretation: str
    cited_explanation_factor: str = ""
    agreement_with_explanation: str = ""


class PerturbationValidationResponse(BaseModel):
    """Model-faithful perturbation validation report returned by FastAPI."""

    forecast_id: str
    forecast_date: str
    model_key: str
    model_type: str
    target_hour: int
    requested_factor: str
    shift_pct: float
    schedule_override: str = "keep"
    original_daily_total: float = 0.0
    perturbed_daily_total: float = 0.0
    daily_delta: float = 0.0
    original_24h: list[float] = Field(default_factory=list)
    perturbed_24h: list[float] = Field(default_factory=list)
    live_probe: PerturbationCheckOut
    total_checks: int
    passed_checks: int
    failed_checks: int
    inconclusive_checks: int
    invalid_test_checks: int
    valid_conclusive_pass_rate: float
    overall_pass_rate: float
    results: list[PerturbationCheckOut]
    limitation_note: str
