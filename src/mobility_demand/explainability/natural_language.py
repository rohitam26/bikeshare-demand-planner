"""Plain-language rendering and technical-jargon safety checks for explanations."""

from __future__ import annotations

import re

import pandas as pd

from mobility_demand.explainability.baseline_explanation import (
    explain_baseline_forecast,
    explain_classical_forecast,
)
from mobility_demand.explainability.feature_attribution import explain_histgbr_forecast
from mobility_demand.explainability.schema import DailyForecastExplanation
from mobility_demand.models.base import BaseForecaster, ForecastOutput
from mobility_demand.models.baseline import SeasonalNaiveBaseline
from mobility_demand.models.classical_forecaster import ClassicalMSTLArimaForecaster
from mobility_demand.models.gradient_boosting import HistGBRForecaster

FORBIDDEN_OPERATOR_JARGON: tuple[str, ...] = (
    "hum",
    "cnt",
    "temp",
    "atemp",
    "windspeed",
    "weathersit",
    "lag_24h",
    "lag_48h",
    "lag_72h",
    "lag_168h",
    "lag_336h",
    "lag_168",
    "max_leaf_nodes",
    "min_samples_leaf",
    "l2_regularization",
    "hr_sin",
    "hr_cos",
    "weekday_sin",
    "weekday_cos",
    "doy_sin",
    "doy_cos",
    "same_hour_rolling_mean_4w",
    "recent_24h_mean",
    "recent_7d_mean",
)


def assert_no_technical_jargon(text: str) -> None:
    """Verify operator-facing text contains no raw internal variable names."""
    for term in FORBIDDEN_OPERATOR_JARGON:
        pattern = rf"\b{re.escape(term)}\b"
        if re.search(pattern, text, flags=re.IGNORECASE):
            raise ValueError(f"Operator explanation leaked internal identifier '{term}'.")


def _format_signed_rentals(val: float) -> str:
    sign = "+" if val >= 0 else "-"
    return f"{sign}{abs(val):,.0f} rentals"


def render_plain_language_explanation(
    explanation: DailyForecastExplanation,
) -> DailyForecastExplanation:
    """Populate operator-friendly plain-language summaries from structured evidence."""
    day_name = pd.Timestamp(explanation.forecast_date).strftime("%A, %b %d, %Y")
    diff = explanation.difference_from_reference
    pct = (
        (diff / explanation.comparable_reference_total * 100.0)
        if explanation.comparable_reference_total > 0
        else 0.0
    )
    rel_phrase = (
        f"{abs(diff):,.0f} rentals ({abs(pct):.1f}%) higher than"
        if diff >= 0
        else f"{abs(diff):,.0f} rentals ({abs(pct):.1f}%) lower than"
    )

    if explanation.selected_model == SeasonalNaiveBaseline.name:
        ev = explanation.daily_evidences[0]
        daily_text = (
            f"For {day_name}, the weekly repeat baseline projects **{explanation.predicted_daily_total:,.0f} total rentals**, "
            f"which is {rel_phrase} a typical comparable day ({explanation.comparable_reference_total:,.0f} rentals). "
            f"Estimate logic: {ev.evidence_method}, copying observed rentals from seven days earlier."
        )
    elif explanation.selected_model == ClassicalMSTLArimaForecaster.name:
        ev_strs = [
            f"{e.human_label} ({_format_signed_rentals(e.contribution_estimate)})"
            for e in explanation.daily_evidences
        ]
        daily_text = (
            f"For {day_name}, the classical time-series model projects **{explanation.predicted_daily_total:,.0f} total rentals**, "
            f"which is {rel_phrase} a typical comparable day ({explanation.comparable_reference_total:,.0f} rentals). "
            f"Decomposition drivers: " + "; ".join(ev_strs) + "."
        )
    else:
        top_factors = explanation.daily_evidences[:3]
        factor_phrases = [
            f"**{e.human_label}** ({e.direction} forecast by {_format_signed_rentals(e.contribution_estimate)} vs. model baseline)"
            for e in top_factors
        ]
        daily_text = (
            f"For {day_name}, the gradient boosting model projects **{explanation.predicted_daily_total:,.0f} total rentals**, "
            f"which is {rel_phrase} a typical comparable day ({explanation.comparable_reference_total:,.0f} rentals). "
            f"Relative to the model's average daily baseline ({explanation.model_expected_daily_baseline:,.0f} rentals), "
            f"the primary drivers are: " + "; ".join(factor_phrases) + "."
        )

    assert_no_technical_jargon(daily_text)

    updated_peaks = []
    for peak in explanation.peak_hours:
        hr_label = f"{peak.hour:02d}:00–{(peak.hour + 1) % 24:02d}:00"
        p_diff = peak.difference_from_reference
        p_phrase = (
            f"{abs(p_diff):,.0f} rentals above"
            if p_diff >= 0
            else f"{abs(p_diff):,.0f} rentals below"
        )
        if explanation.selected_model == SeasonalNaiveBaseline.name:
            ev = peak.evidences[0]
            p_text = (
                f"Peak window {hr_label}: **{peak.predicted_demand:,.0f} expected rentals** "
                f"({p_phrase} comparable reference {peak.comparable_reference_demand:,.0f}), "
                f"copied directly from {ev.human_label}."
            )
        elif explanation.selected_model == ClassicalMSTLArimaForecaster.name:
            drivers = ", ".join(
                f"{e.human_label} ({_format_signed_rentals(e.contribution_estimate)})"
                for e in peak.evidences
            )
            p_text = (
                f"Peak window {hr_label}: **{peak.predicted_demand:,.0f} expected rentals** "
                f"({p_phrase} comparable reference {peak.comparable_reference_demand:,.0f}). "
                f"Seasonal & trend breakdown: {drivers}."
            )
        else:
            drivers = ", ".join(
                f"{e.human_label} ({_format_signed_rentals(e.contribution_estimate)})"
                for e in peak.evidences[:2]
            )
            p_text = (
                f"Peak window {hr_label}: **{peak.predicted_demand:,.0f} expected rentals** "
                f"({p_phrase} comparable reference {peak.comparable_reference_demand:,.0f}). "
                f"Leading model factors vs. average hour: {drivers}."
            )

        assert_no_technical_jargon(p_text)
        updated_peaks.append(peak.model_copy(update={"summary_text": p_text}))

    return explanation.model_copy(
        update={
            "daily_summary_text": daily_text,
            "peak_hours": updated_peaks,
        }
    )


def generate_model_explanation(
    model: BaseForecaster,
    forecast: ForecastOutput,
    history: pd.DataFrame,
    target_date: str | pd.Timestamp,
) -> DailyForecastExplanation:
    """Dispatch model-faithful explanation generation based on the selected model."""
    if isinstance(model, HistGBRForecaster):
        raw = explain_histgbr_forecast(model, forecast, history, target_date)
    elif isinstance(model, SeasonalNaiveBaseline):
        raw = explain_baseline_forecast(forecast, history, target_date)
    elif isinstance(model, ClassicalMSTLArimaForecaster):
        raw = explain_classical_forecast(forecast, history, target_date)
    else:
        raise TypeError(f"Unsupported model type for explanation: {type(model).__name__}")
    return render_plain_language_explanation(raw)
