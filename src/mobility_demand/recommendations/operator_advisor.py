"""Aggregate system-level operational preparation and redistribution advisor."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from mobility_demand.explainability.schema import DailyForecastExplanation
from mobility_demand.uncertainty.calibrator import DayReliabilityAssessment


class OperationalRecommendation(BaseModel):
    """Aggregate operational planning guidance strictly scoped to system-wide demand."""

    forecast_date: str
    selected_model: str
    peak_windows: list[str] = Field(default_factory=list)
    preparation_windows: list[str] = Field(default_factory=list)
    redistribution_windows: list[str] = Field(default_factory=list)
    action_items: list[str] = Field(default_factory=list)
    scope_limitation: str = (
        "Scope limitation: Forecasts represent city-wide aggregate hourly rentals across the "
        "entire network. They do not indicate station-level inventory, individual dock shortages, "
        "or vehicle routing schedules."
    )


def generate_operational_recommendations(
    predictions: np.ndarray,
    explanation: DailyForecastExplanation,
    reliability: DayReliabilityAssessment,
) -> OperationalRecommendation:
    """Generate concise, evidence-proportional operational guidance from selected-model outputs."""
    preds = np.asarray(predictions, dtype=float)
    sorted_peaks = sorted(explanation.peak_hours, key=lambda p: p.predicted_demand, reverse=True)

    peak_windows = [
        f"{p.hour:02d}:00–{(p.hour + 1) % 24:02d}:00 (~{p.predicted_demand:,.0f} rentals)"
        for p in sorted_peaks
    ]

    prep_hours = sorted({max(0, p.hour - 1) for p in sorted_peaks})
    prep_windows = [f"{h:02d}:00–{(h + 1) % 24:02d}:00" for h in prep_hours]

    # Identify low-demand shoulder hours before the main peaks for network-wide rebalancing staging
    low_hours = [int(h) for h in np.argsort(preds)[:4] if 0 <= h <= 23]
    midday_candidate = int(np.argmin(preds[10:15]) + 10) if len(preds) >= 15 else 12
    redistribution_windows = [
        f"Overnight staging ({min(low_hours):02d}:00–{min(max(low_hours) + 1, 6):02d}:00)",
        f"Midday lull window ({midday_candidate:02d}:00–{midday_candidate + 1:02d}:00, ~{preds[midday_candidate]:,.0f} rentals)",
    ]

    actions: list[str] = []
    if sorted_peaks:
        top = sorted_peaks[0]
        actions.append(
            f"Prioritize pre-peak fleet readiness before {top.hour:02d}:00 (highest projected "
            f"demand at ~{top.predicted_demand:,.0f} rentals, "
            f"{top.difference_from_reference:+.0f} vs. comparable reference)."
        )

    diff_pct = (
        (explanation.difference_from_reference / explanation.comparable_reference_total * 100.0)
        if explanation.comparable_reference_total > 0
        else 0.0
    )
    if diff_pct >= 12.0:
        actions.append(
            f"Projected daily volume ({explanation.predicted_daily_total:,.0f} rentals) is "
            f"{diff_pct:.1f}% above a typical comparable day; schedule extra field crew capacity "
            f"around {', '.join(prep_windows)}."
        )
    elif diff_pct <= -12.0:
        actions.append(
            f"Projected daily volume ({explanation.predicted_daily_total:,.0f} rentals) is "
            f"{abs(diff_pct):.1f}% below a typical comparable day; prioritize preventive maintenance "
            f"during low-demand windows."
        )
    else:
        actions.append(
            f"Projected daily volume ({explanation.predicted_daily_total:,.0f} rentals) tracks "
            "close to comparable historical days; follow standard shift staffing."
        )

    if reliability.is_unusual_day:
        actions.append(
            f"Monitor live early-day pickup pace closely ({reliability.reliability_level}): "
            "flex standby redistribution capacity if actual morning ridership diverges from forecast."
        )

    return OperationalRecommendation(
        forecast_date=explanation.forecast_date,
        selected_model=explanation.selected_model,
        peak_windows=peak_windows,
        preparation_windows=prep_windows,
        redistribution_windows=redistribution_windows,
        action_items=actions,
    )
