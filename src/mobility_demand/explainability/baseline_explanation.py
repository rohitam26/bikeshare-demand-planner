"""Rule-faithful and seasonal-decomposition explanations for Baseline and Classical models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mobility_demand.explainability.feature_attribution import compute_comparable_day_reference
from mobility_demand.explainability.schema import (
    DailyForecastExplanation,
    ExplanationEvidence,
    PeakHourExplanation,
)
from mobility_demand.models.base import ForecastOutput


def _dir(val: float, eps: float = 0.5) -> str:
    if val > eps:
        return "increases"
    if val < -eps:
        return "decreases"
    return "neutral"


def explain_baseline_forecast(
    forecast: ForecastOutput,
    history: pd.DataFrame,
    target_date: str | pd.Timestamp,
) -> DailyForecastExplanation:
    """Explain ``SeasonalNaiveBaseline`` directly from its previous-week lookup rules."""
    ref_map, ref_daily_total, _ = compute_comparable_day_reference(
        history, target_date, forecast.forecast_origin
    )
    preds = np.asarray(forecast.predictions, dtype=float)
    pred_daily_total = float(preds.sum())
    daily_diff = pred_daily_total - ref_daily_total
    hour_records = forecast.metadata["hour_records"]

    fallback_count = sum(1 for r in hour_records if r["source"] != "same_hour_last_week")
    limitation = (
        "This baseline copies the previous week's observed rentals directly and does not adjust "
        "for upcoming holidays, recent demand shifts, or weather."
    )

    daily_evidences = [
        ExplanationEvidence(
            factor="same_hour_last_week_copy",
            human_label="Demand recorded at the same hours seven days earlier",
            direction=_dir(daily_diff, eps=5.0),
            contribution_estimate=round(daily_diff, 1),
            reference_value=round(ref_daily_total, 1),
            selected_model=forecast.model_name,
            prediction_context=f"Daily total for {pd.Timestamp(target_date).strftime('%Y-%m-%d')}",
            forecast_time_availability="Observed history strictly prior to forecast origin",
            evidence_method=(
                f"Direct 168-hour seasonal lookup ({24 - fallback_count}/24 exact matches, "
                f"{fallback_count} historical fallbacks)"
            ),
            reliability_limitation=limitation,
        )
    ]

    peak_indices = np.argsort(preds)[::-1][:3]
    peak_explanations: list[PeakHourExplanation] = []
    for idx in peak_indices:
        rec = hour_records[int(idx)]
        hr = int(rec["hour"])
        pred_val = float(preds[int(idx)])
        ref_val = float(ref_map[hr])
        diff_val = pred_val - ref_val
        ref_ts_human = pd.Timestamp(rec["reference_timestamp"]).strftime("%A %b %d at %H:%M")

        source_human = (
            f"Same hour last week ({ref_ts_human})"
            if rec["source"] == "same_hour_last_week"
            else f"Historical fallback reference ({ref_ts_human})"
        )
        hr_ev = ExplanationEvidence(
            factor="previous_week_observation",
            human_label=source_human,
            direction=_dir(diff_val, eps=1.0),
            contribution_estimate=round(diff_val, 1),
            reference_value=round(ref_val, 1),
            selected_model=forecast.model_name,
            prediction_context=f"Peak hour {hr:02d}:00",
            forecast_time_availability="Observed history strictly prior to forecast origin",
            evidence_method="Direct historical observation lookup",
            reliability_limitation=limitation,
        )
        peak_explanations.append(
            PeakHourExplanation(
                hour=hr,
                timestamp=forecast.timestamps[int(idx)].strftime("%Y-%m-%d %H:%M"),
                predicted_demand=round(pred_val, 1),
                comparable_reference_demand=round(ref_val, 1),
                difference_from_reference=round(diff_val, 1),
                summary_text="",
                evidences=[hr_ev],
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
        model_expected_daily_baseline=round(ref_daily_total, 1),
        reconciliation_abs_error=0.0,
        daily_summary_text="",
        daily_evidences=daily_evidences,
        peak_hours=peak_explanations,
    )


def explain_classical_forecast(
    forecast: ForecastOutput,
    history: pd.DataFrame,
    target_date: str | pd.Timestamp,
) -> DailyForecastExplanation:
    """Explain ``ClassicalMSTLArimaForecaster`` via its additive trend + daily + weekly components."""
    ref_map, ref_daily_total, _ = compute_comparable_day_reference(
        history, target_date, forecast.forecast_origin
    )
    preds = np.asarray(forecast.predictions, dtype=float)
    pred_daily_total = float(preds.sum())
    daily_diff = pred_daily_total - ref_daily_total

    deseason = np.asarray(forecast.metadata["deseasonalized_forecast"], dtype=float)
    s24 = np.asarray(forecast.metadata["daily_seasonal_component"], dtype=float)
    s168 = np.asarray(forecast.metadata["weekly_seasonal_component"], dtype=float)
    raw_sum = deseason + s24 + s168
    reconcile_err = float(np.max(np.abs(np.clip(raw_sum, 0.0, None) - preds)))

    limitation = (
        "The classical decomposition captures daily and weekly cycles from recent history, "
        "but does not explicitly encode public holidays or target-day weather."
    )

    daily_evidences = [
        ExplanationEvidence(
            factor="recent_trend_level",
            human_label="Recent trend level and short-term momentum",
            direction=_dir(float(deseason.sum()) - ref_daily_total, eps=5.0),
            contribution_estimate=round(float(deseason.sum()), 1),
            reference_value=round(ref_daily_total, 1),
            selected_model=forecast.model_name,
            prediction_context="Daily deseasonalized trend component",
            forecast_time_availability="Observed history strictly prior to forecast origin",
            evidence_method="ARIMA forecast on MSTL trend+remainder",
            reliability_limitation=limitation,
        ),
        ExplanationEvidence(
            factor="weekly_seasonal_cycle",
            human_label="Weekly day-of-week seasonal effect",
            direction=_dir(float(s168.sum()), eps=5.0),
            contribution_estimate=round(float(s168.sum()), 1),
            reference_value=0.0,
            selected_model=forecast.model_name,
            prediction_context="Daily sum of 168-hour seasonal component",
            forecast_time_availability="Observed history strictly prior to forecast origin",
            evidence_method="MSTL 168-hour seasonal decomposition",
            reliability_limitation=limitation,
        ),
    ]

    peak_indices = np.argsort(preds)[::-1][:3]
    peak_explanations: list[PeakHourExplanation] = []
    for idx in peak_indices:
        i = int(idx)
        hr = int(forecast.timestamps[i].hour)
        pred_val = float(preds[i])
        ref_val = float(ref_map[hr])
        diff_val = pred_val - ref_val

        hr_evidences = [
            ExplanationEvidence(
                factor="daily_seasonal_cycle",
                human_label="Time-of-day seasonal curve",
                direction=_dir(float(s24[i]), eps=1.0),
                contribution_estimate=round(float(s24[i]), 1),
                reference_value=0.0,
                selected_model=forecast.model_name,
                prediction_context=f"Peak hour {hr:02d}:00",
                forecast_time_availability="Observed history strictly prior to forecast origin",
                evidence_method="MSTL 24-hour seasonal component",
                reliability_limitation=limitation,
            ),
            ExplanationEvidence(
                factor="weekly_seasonal_cycle",
                human_label="Day-of-week seasonal adjustment",
                direction=_dir(float(s168[i]), eps=1.0),
                contribution_estimate=round(float(s168[i]), 1),
                reference_value=0.0,
                selected_model=forecast.model_name,
                prediction_context=f"Peak hour {hr:02d}:00",
                forecast_time_availability="Observed history strictly prior to forecast origin",
                evidence_method="MSTL 168-hour seasonal component",
                reliability_limitation=limitation,
            ),
            ExplanationEvidence(
                factor="recent_trend_level",
                human_label="Baseline recent demand level",
                direction="increases" if deseason[i] > 0 else "neutral",
                contribution_estimate=round(float(deseason[i]), 1),
                reference_value=round(ref_val, 1),
                selected_model=forecast.model_name,
                prediction_context=f"Peak hour {hr:02d}:00",
                forecast_time_availability="Observed history strictly prior to forecast origin",
                evidence_method="ARIMA trend+remainder forecast",
                reliability_limitation=limitation,
            ),
        ]

        peak_explanations.append(
            PeakHourExplanation(
                hour=hr,
                timestamp=forecast.timestamps[i].strftime("%Y-%m-%d %H:%M"),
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
        model_expected_daily_baseline=round(float(deseason.sum()), 1),
        reconciliation_abs_error=round(reconcile_err, 6),
        daily_summary_text="",
        daily_evidences=daily_evidences,
        peak_hours=peak_explanations,
    )
