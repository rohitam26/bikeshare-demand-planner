"""Aggregate system-level operational readiness, buffer heuristic, and dispatch export."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from mobility_demand.explainability.schema import DailyForecastExplanation
from mobility_demand.uncertainty.calibrator import DayReliabilityAssessment

# Pre-test calibrated baseline: mean hourly [q10, q90] span across 24h in
# artifacts/evaluation/pretest_residual_calibrator.joblib (calibration_rows=670, 78.51% coverage).
CALIBRATED_MEAN_INTERVAL_WIDTH_BASELINE: float = 166.57

BUFFER_HEURISTIC_DISCLAIMER: str = (
    "Planning heuristic for aggregate city-wide demand only (from pre-test residual quantiles). "
    "Does not represent individual station inventory, dock capacity, bike locations, or van routes, "
    "and q90 upper bounds are not guaranteed demand requirements."
)


class OperationalReadiness(BaseModel):
    """VerifyMe dispatch readiness assessment grounded in pre-test calibration and regime checks."""

    status: Literal["AUTO-DISPATCH READY", "HUMAN DISPATCH REVIEW REQUIRED"]
    reason: str
    warning: str
    recommended_action: str
    mean_interval_width: float
    calibrated_baseline_width: float = CALIBRATED_MEAN_INTERVAL_WIDTH_BASELINE


class PeakBufferRecommendation(BaseModel):
    """Aggregate upside tail buffer around a top-3 predicted peak hour."""

    rank: int
    hour: int
    hour_window: str
    expected_rentals: float
    q10_lower: float
    q90_upper: float
    upper_buffer: float
    suggested_preparation: str


class OperationalRecommendation(BaseModel):
    """Aggregate operational planning guidance strictly scoped to system-wide demand."""

    forecast_date: str
    selected_model: str
    peak_windows: list[str] = Field(default_factory=list)
    preparation_windows: list[str] = Field(default_factory=list)
    redistribution_windows: list[str] = Field(default_factory=list)
    action_items: list[str] = Field(default_factory=list)
    readiness: OperationalReadiness | None = None
    peak_buffers: list[PeakBufferRecommendation] = Field(default_factory=list)
    buffer_heuristic_disclaimer: str = BUFFER_HEURISTIC_DISCLAIMER
    scope_limitation: str = (
        "Scope limitation: Forecasts represent city-wide aggregate hourly rentals across the "
        "entire network. They do not indicate station-level inventory, individual dock shortages, "
        "or vehicle routing schedules."
    )


def assess_operational_readiness(
    reliability: DayReliabilityAssessment,
    *,
    calibrated_baseline_width: float = CALIBRATED_MEAN_INTERVAL_WIDTH_BASELINE,
) -> OperationalReadiness:
    """Classify day-ahead dispatch readiness using historical reliability signals and interval width."""
    widths = [max(0.0, iv.upper_80 - iv.lower_80) for iv in reliability.hourly_intervals]
    mean_width = round(float(np.mean(widths)), 2) if widths else 0.0
    width_exceeded = mean_width > calibrated_baseline_width
    needs_review = (
        reliability.reliability_level != "Normal" or reliability.is_unusual_day or width_exceeded
    )

    if needs_review:
        triggers: list[str] = []
        if reliability.reliability_level != "Normal":
            triggers.append(f"Reliability level is '{reliability.reliability_level}'")
        if reliability.reasons:
            triggers.append(f"{len(reliability.reasons)} sparse-regime/volatility flag(s) active")
        if width_exceeded:
            triggers.append(
                f"mean 80% interval width ({mean_width:.1f} rides/hr) exceeds calibrated "
                f"baseline ({calibrated_baseline_width:.1f})"
            )
        reason = "; ".join(triggers) if triggers else "Elevated forecast uncertainty detected."
        warning = (
            " | ".join(reliability.reasons) if reliability.reasons else reliability.operator_message
        )
        return OperationalReadiness(
            status="HUMAN DISPATCH REVIEW REQUIRED",
            reason=reason,
            warning=warning,
            recommended_action=(
                "Require coordinator review of pre-peak shift buffers before releasing schedule; "
                "monitor early morning pickups because target-day weather is excluded."
            ),
            mean_interval_width=mean_width,
            calibrated_baseline_width=calibrated_baseline_width,
        )

    return OperationalReadiness(
        status="AUTO-DISPATCH READY",
        reason=(
            f"Normal calendar/volatility regime (mean 80% width {mean_width:.1f} <= "
            f"{calibrated_baseline_width:.1f} pre-test baseline)."
        ),
        warning=(
            "Target-day weather is excluded at (D - 1) 23:00; verify local forecast before storms."
        ),
        recommended_action=(
            "Proceed with standard pre-peak staging windows; keep normal intra-day monitoring active."
        ),
        mean_interval_width=mean_width,
        calibrated_baseline_width=calibrated_baseline_width,
    )


def generate_operational_recommendations(
    predictions: np.ndarray,
    explanation: DailyForecastExplanation,
    reliability: DayReliabilityAssessment,
) -> OperationalRecommendation:
    """Generate concise, evidence-proportional operational guidance from selected-model outputs."""
    preds = np.asarray(predictions, dtype=float)
    sorted_peaks = sorted(explanation.peak_hours, key=lambda p: p.predicted_demand, reverse=True)
    intervals_by_hr = {iv.hour: iv for iv in reliability.hourly_intervals}

    peak_windows = [
        f"{p.hour:02d}:00–{(p.hour + 1) % 24:02d}:00 (~{p.predicted_demand:,.0f} rentals)"
        for p in sorted_peaks
    ]

    prep_hours = sorted({max(0, p.hour - 1) for p in sorted_peaks})
    prep_windows = [f"{h:02d}:00–{(h + 1) % 24:02d}:00" for h in prep_hours]

    low_hours = [int(h) for h in np.argsort(preds)[:4] if 0 <= h <= 23]
    midday_candidate = int(np.argmin(preds[10:15]) + 10) if len(preds) >= 15 else 12
    redistribution_windows = [
        f"Overnight staging ({min(low_hours):02d}:00–{min(max(low_hours) + 1, 6):02d}:00)",
        f"Midday lull window ({midday_candidate:02d}:00–{midday_candidate + 1:02d}:00, ~{preds[midday_candidate]:,.0f} rentals)",
    ]

    peak_buffers: list[PeakBufferRecommendation] = []
    for rank, peak in enumerate(sorted_peaks[:3], start=1):
        hr = int(peak.hour)
        iv = intervals_by_hr.get(hr)
        lower = float(iv.lower_80) if iv is not None else max(0.0, float(peak.predicted_demand))
        upper = float(iv.upper_80) if iv is not None else float(peak.predicted_demand)
        upper_buf = round(max(0.0, upper - float(peak.predicted_demand)), 1)
        prep_hr = (hr - 1) % 24
        peak_buffers.append(
            PeakBufferRecommendation(
                rank=rank,
                hour=hr,
                hour_window=f"{hr:02d}:00–{(hr + 1) % 24:02d}:00",
                expected_rentals=round(float(peak.predicted_demand), 1),
                q10_lower=round(lower, 1),
                q90_upper=round(upper, 1),
                upper_buffer=upper_buf,
                suggested_preparation=(
                    f"Stage aggregate readiness by {prep_hr:02d}:00 with +{upper_buf:,.0f} "
                    "upside tail contingency (system-wide heuristic only)."
                ),
            )
        )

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

    readiness = assess_operational_readiness(reliability)
    return OperationalRecommendation(
        forecast_date=explanation.forecast_date,
        selected_model=explanation.selected_model,
        peak_windows=peak_windows,
        preparation_windows=prep_windows,
        redistribution_windows=redistribution_windows,
        action_items=actions,
        readiness=readiness,
        peak_buffers=peak_buffers,
    )


def build_dispatch_sheet_dataframe(
    *,
    forecast: Any,
    explanation: DailyForecastExplanation,
    reliability: DayReliabilityAssessment,
    recommendation: OperationalRecommendation,
    actual_hourly: dict[int, float] | None = None,
) -> pd.DataFrame:
    """Build a 24-row operator dispatch CSV sheet preserving missing actuals without fabrication."""
    intervals_by_hr = {iv.hour: iv for iv in reliability.hourly_intervals}
    sorted_peaks = sorted(explanation.peak_hours, key=lambda p: p.predicted_demand, reverse=True)
    peak_rank_by_hr = {int(p.hour): rank for rank, p in enumerate(sorted_peaks[:3], start=1)}
    peak_by_hr = {int(p.hour): p for p in sorted_peaks}

    default_driver = (
        f"{explanation.daily_evidences[0].human_label} ({explanation.daily_evidences[0].direction})"
        if explanation.daily_evidences
        else "Historical demand & calendar pattern"
    )
    readiness_label = (
        recommendation.readiness.status
        if recommendation.readiness is not None
        else assess_operational_readiness(reliability).status
    )

    actuals = actual_hourly or {}
    rows: list[dict[str, Any]] = []
    for idx, ts in enumerate(forecast.timestamps):
        hr = int(ts.hour)
        pred_val = round(float(forecast.predictions[idx]), 1)
        iv = intervals_by_hr.get(hr)
        q10_val = round(float(iv.lower_80), 1) if iv is not None else round(max(0.0, pred_val), 1)
        q90_val = round(float(iv.upper_80), 1) if iv is not None else round(pred_val, 1)

        peak_info = peak_by_hr.get(hr)
        if peak_info is not None and peak_info.evidences:
            top_ev = peak_info.evidences[0]
            driver_str = f"{top_ev.human_label} ({top_ev.direction})"
        else:
            driver_str = default_driver

        obs_val = float(actuals[hr]) if hr in actuals else pd.NA
        rank_val = peak_rank_by_hr[hr] if hr in peak_rank_by_hr else pd.NA

        rows.append(
            {
                "forecast_date": explanation.forecast_date,
                "hour": hr,
                "predicted_rentals": pred_val,
                "q10": q10_val,
                "q90": q90_val,
                "actual_rentals": obs_val,
                "peak_hour_rank": rank_val,
                "is_peak_hour": hr in peak_rank_by_hr,
                "operational_driver": driver_str,
                "reliability_status": reliability.reliability_level,
                "readiness_status": readiness_label,
            }
        )

    df = pd.DataFrame(rows)
    df["peak_hour_rank"] = df["peak_hour_rank"].astype("Int64")
    return df
