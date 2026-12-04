"""Model-specific TreeSHAP and classical decomposition attribution logic."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

from mobility_demand.explainability.schema import (
    DailyForecastExplanation,
    ExplanationEvidence,
    PeakHourExplanation,
)
from mobility_demand.features.calendar import build_known_calendar_frame
from mobility_demand.features.contract import get_target_day_timestamps
from mobility_demand.models.base import ForecastOutput
from mobility_demand.models.gradient_boosting import HistGBRForecaster

# Human-readable factor groupings ensuring zero raw technical variable leakage
FACTOR_GROUP_MAP: dict[str, tuple[str, str, str]] = {
    "hr": ("time_of_day", "Time of day", "Known in advance (hourly schedule)"),
    "hr_sin": ("time_of_day", "Time of day", "Known in advance (hourly schedule)"),
    "hr_cos": ("time_of_day", "Time of day", "Known in advance (hourly schedule)"),
    "weekday": (
        "day_type_calendar",
        "Day of week and holiday schedule",
        "Known in advance (calendar)",
    ),
    "weekday_sin": (
        "day_type_calendar",
        "Day of week and holiday schedule",
        "Known in advance (calendar)",
    ),
    "weekday_cos": (
        "day_type_calendar",
        "Day of week and holiday schedule",
        "Known in advance (calendar)",
    ),
    "is_weekend": (
        "day_type_calendar",
        "Day of week and holiday schedule",
        "Known in advance (calendar)",
    ),
    "holiday": (
        "day_type_calendar",
        "Day of week and holiday schedule",
        "Known in advance (holiday calendar)",
    ),
    "workingday": (
        "day_type_calendar",
        "Day of week and holiday schedule",
        "Known in advance (working-day calendar)",
    ),
    "mnth": (
        "seasonal_calendar",
        "Seasonal calendar and year-over-year level",
        "Known in advance (calendar)",
    ),
    "season": (
        "seasonal_calendar",
        "Seasonal calendar and year-over-year level",
        "Known in advance (calendar)",
    ),
    "yr": (
        "seasonal_calendar",
        "Seasonal calendar and year-over-year level",
        "Known in advance (calendar)",
    ),
    "day_of_year": (
        "seasonal_calendar",
        "Seasonal calendar and year-over-year level",
        "Known in advance (calendar)",
    ),
    "doy_sin": (
        "seasonal_calendar",
        "Seasonal calendar and year-over-year level",
        "Known in advance (calendar)",
    ),
    "doy_cos": (
        "seasonal_calendar",
        "Seasonal calendar and year-over-year level",
        "Known in advance (calendar)",
    ),
    "lag_168h": (
        "weekly_pattern",
        "Demand at this hour during previous weeks",
        "Observed history prior to forecast origin",
    ),
    "lag_336h": (
        "weekly_pattern",
        "Demand at this hour during previous weeks",
        "Observed history prior to forecast origin",
    ),
    "same_hour_rolling_mean_4w": (
        "weekly_pattern",
        "Demand at this hour during previous weeks",
        "Observed history prior to forecast origin",
    ),
    "same_hour_rolling_std_4w": (
        "weekly_pattern",
        "Demand at this hour during previous weeks",
        "Observed history prior to forecast origin",
    ),
    "lag_24h": (
        "recent_demand",
        "Demand observed during recent days",
        "Observed history prior to forecast origin",
    ),
    "lag_48h": (
        "recent_demand",
        "Demand observed during recent days",
        "Observed history prior to forecast origin",
    ),
    "lag_72h": (
        "recent_demand",
        "Demand observed during recent days",
        "Observed history prior to forecast origin",
    ),
    "recent_24h_mean": (
        "recent_demand",
        "Demand observed during recent days",
        "Observed history prior to forecast origin",
    ),
    "recent_24h_std": (
        "recent_demand",
        "Demand observed during recent days",
        "Observed history prior to forecast origin",
    ),
    "recent_7d_mean": (
        "recent_demand",
        "Demand observed during recent days",
        "Observed history prior to forecast origin",
    ),
    "recent_28d_mean": (
        "recent_demand",
        "Demand observed during recent days",
        "Observed history prior to forecast origin",
    ),
    "recent_trend_7d_vs_28d": (
        "recent_demand",
        "Demand observed during recent days",
        "Observed history prior to forecast origin",
    ),
}


def compute_comparable_day_reference(
    history: pd.DataFrame,
    target_date: str | pd.Timestamp,
    forecast_origin: pd.Timestamp,
    lookback_days: int = 56,
) -> tuple[dict[int, float], float, str]:
    """Compute a mathematically explicit comparable-day hourly profile from pre-origin data.

    Matches target day's working-day vs. non-working-day calendar regime over the
    trailing ``lookback_days`` strictly prior to ``forecast_origin``.
    """
    origin = pd.Timestamp(forecast_origin)
    hist = history.copy()
    hist["timestamp"] = pd.to_datetime(hist["timestamp"])
    hist = hist[hist["timestamp"] <= origin].copy()
    cutoff = origin - pd.Timedelta(days=lookback_days)
    recent = hist[hist["timestamp"] >= cutoff].copy()
    if recent.empty:
        recent = hist

    target_cal = build_known_calendar_frame(get_target_day_timestamps(target_date))
    target_workingday = int(target_cal["workingday"].iloc[0])
    target_is_holiday = int(target_cal["holiday"].iloc[0])

    hist_cal = build_known_calendar_frame(pd.DatetimeIndex(recent["timestamp"]))
    recent = recent.reset_index(drop=True)
    recent["workingday_cal"] = hist_cal["workingday"]
    recent["hr_cal"] = hist_cal["hr"]

    comparable = recent[recent["workingday_cal"] == target_workingday]
    if comparable.empty:
        comparable = recent

    hourly_ref = comparable.groupby("hr_cal")["cnt"].mean().astype(float).to_dict()
    overall_hr = recent.groupby("hr_cal")["cnt"].mean().astype(float).to_dict()
    ref_map = {
        h: float(hourly_ref.get(h, overall_hr.get(h, float(recent["cnt"].mean()))))
        for h in range(24)
    }
    daily_ref_total = float(sum(ref_map.values()))

    day_label = (
        "non-working / holiday-type days"
        if (target_workingday == 0 or target_is_holiday == 1)
        else "typical working days"
    )
    ref_description = f"Average hourly rentals across {day_label} during the {lookback_days} days prior to forecast origin"
    return ref_map, daily_ref_total, ref_description


def _direction(val: float, eps: float = 0.5) -> str:
    if val > eps:
        return "increases"
    if val < -eps:
        return "decreases"
    return "neutral"


def _group_row_shap(
    feature_names: list[str], shap_row: np.ndarray
) -> dict[str, tuple[str, str, float]]:
    grouped: dict[str, list[Any]] = {}
    for fname, sval in zip(feature_names, shap_row, strict=True):
        g_key, g_label, g_avail = FACTOR_GROUP_MAP.get(
            fname,
            (
                "other_features",
                "Other historical schedule patterns",
                "Available at forecast origin",
            ),
        )
        if g_key not in grouped:
            grouped[g_key] = [g_label, g_avail, 0.0]
        grouped[g_key][2] += float(sval)
    return {k: (v[0], v[1], float(v[2])) for k, v in grouped.items()}


def explain_histgbr_forecast(
    model: HistGBRForecaster,
    forecast: ForecastOutput,
    history: pd.DataFrame,
    target_date: str | pd.Timestamp,
) -> DailyForecastExplanation:
    """Generate TreeSHAP-backed daily and top-3 peak-hour explanations for ``HistGBRForecaster``."""
    if model.estimator is None:
        raise RuntimeError("HistGBRForecaster must be fitted before explaining predictions.")

    features_df: pd.DataFrame = forecast.metadata["features"]
    feature_names = list(features_df.columns)
    explainer = shap.TreeExplainer(model.estimator)
    shap_values = np.asarray(explainer.shap_values(features_df), dtype=float)
    expected_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])

    raw_preds = np.asarray(model.estimator.predict(features_df), dtype=float)
    reconstructed_raw = expected_val + shap_values.sum(axis=1)
    reconciliation_abs_error = float(np.max(np.abs(raw_preds - reconstructed_raw)))

    ref_map, ref_daily_total, ref_desc = compute_comparable_day_reference(
        history, target_date, forecast.forecast_origin
    )
    preds = np.asarray(forecast.predictions, dtype=float)
    pred_daily_total = float(preds.sum())
    daily_diff = pred_daily_total - ref_daily_total

    # Aggregate hourly SHAP values cleanly across 24 hours (no double counting)
    daily_shap_sum = shap_values.sum(axis=0)
    grouped_daily = _group_row_shap(feature_names, daily_shap_sum)
    sorted_daily_groups = sorted(grouped_daily.items(), key=lambda kv: abs(kv[1][2]), reverse=True)

    limitation_msg = (
        "Target-day weather is excluded because observed weather is unavailable at forecast origin; "
        "sharp weather shifts may cause actual rentals to differ."
    )
    daily_evidences = [
        ExplanationEvidence(
            factor=g_key,
            human_label=g_label,
            direction=_direction(g_val, eps=5.0),
            contribution_estimate=round(g_val, 1),
            reference_value=round(expected_val * 24.0, 1),
            selected_model=forecast.model_name,
            prediction_context=f"Daily total forecast for {pd.Timestamp(target_date).strftime('%Y-%m-%d')}",
            forecast_time_availability=g_avail,
            evidence_method="Exact TreeSHAP summed across all 24 forecast hours",
            reliability_limitation=limitation_msg,
        )
        for g_key, (g_label, g_avail, g_val) in sorted_daily_groups
    ]

    # Top 3 predicted peak hours
    peak_indices = np.argsort(preds)[::-1][:3]
    peak_explanations: list[PeakHourExplanation] = []
    for idx in peak_indices:
        hr = int(forecast.timestamps[idx].hour)
        ts_str = forecast.timestamps[idx].strftime("%Y-%m-%d %H:%M")
        pred_val = float(preds[idx])
        ref_val = float(ref_map[hr])
        diff_val = pred_val - ref_val

        grouped_hr = _group_row_shap(feature_names, shap_values[idx])
        top_hr_groups = sorted(grouped_hr.items(), key=lambda kv: abs(kv[1][2]), reverse=True)[:3]
        hr_evidences = [
            ExplanationEvidence(
                factor=g_key,
                human_label=g_label,
                direction=_direction(g_val, eps=1.0),
                contribution_estimate=round(g_val, 1),
                reference_value=round(expected_val, 1),
                selected_model=forecast.model_name,
                prediction_context=f"Peak hour {hr:02d}:00 on {pd.Timestamp(target_date).strftime('%Y-%m-%d')}",
                forecast_time_availability=g_avail,
                evidence_method="TreeSHAP local attribution",
                reliability_limitation=limitation_msg,
            )
            for g_key, (g_label, g_avail, g_val) in top_hr_groups
        ]

        peak_explanations.append(
            PeakHourExplanation(
                hour=hr,
                timestamp=ts_str,
                predicted_demand=round(pred_val, 1),
                comparable_reference_demand=round(ref_val, 1),
                difference_from_reference=round(diff_val, 1),
                summary_text="",
                evidences=hr_evidences,
            )
        )

    return DailyForecastExplanation(
        forecast_date=pd.Timestamp(target_date).strftime("%Y-%m-%d"),
        forecast_origin=forecast.forecast_origin.strftime("%Y-%m-%d %H:%M"),
        selected_model=forecast.model_name,
        model_type=forecast.model_type,
        predicted_daily_total=round(pred_daily_total, 1),
        comparable_reference_total=round(ref_daily_total, 1),
        difference_from_reference=round(daily_diff, 1),
        model_expected_daily_baseline=round(expected_val * 24.0, 1),
        reconciliation_abs_error=round(reconciliation_abs_error, 6),
        daily_summary_text=ref_desc,
        daily_evidences=daily_evidences,
        peak_hours=peak_explanations,
    )
