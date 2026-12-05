"""Structured evidence schemas for model-faithful forecast explanations."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ExplanationEvidence(BaseModel):
    """Structured evidence backing every natural-language explanation statement."""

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


class PeakHourExplanation(BaseModel):
    """Model-faithful explanation for one of the top-three predicted peak hours."""

    hour: int
    timestamp: str
    predicted_demand: float
    comparable_reference_demand: float
    difference_from_reference: float
    summary_text: str
    evidences: list[ExplanationEvidence] = Field(default_factory=list)


class DailyForecastExplanation(BaseModel):
    """Complete model-faithful daily + top-3 peak-hour explanation payload."""

    forecast_date: str
    forecast_origin: str
    selected_model: str
    model_type: str
    predicted_daily_total: float
    comparable_reference_total: float
    difference_from_reference: float
    model_expected_daily_baseline: float | None = None
    reconciliation_abs_error: float | None = None
    daily_summary_text: str
    daily_evidences: list[ExplanationEvidence] = Field(default_factory=list)
    peak_hours: list[PeakHourExplanation] = Field(default_factory=list)
    non_causal_disclaimer: str = (
        "Factor contributions reflect how the forecasting model uses historical demand "
        "and calendar patterns available before the day begins; they measure statistical "
        "attribution within the model rather than causal effects."
    )
