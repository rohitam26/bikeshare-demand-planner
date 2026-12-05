"""Tests for model-faithful explainability, perturbation validation, uncertainty, and advisor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mobility_demand.explainability import (
    assert_no_technical_jargon,
    generate_model_explanation,
    validate_histgbr_perturbations,
)
from mobility_demand.features.builder import FeatureConfig
from mobility_demand.forecasting.splits import get_forecast_origin
from mobility_demand.models import (
    ClassicalMSTLArimaForecaster,
    HistGBRForecaster,
    SeasonalNaiveBaseline,
)
from mobility_demand.recommendations import generate_operational_recommendations
from mobility_demand.uncertainty import ResidualCalibrator


def _make_history_with_holiday(days: int = 42, end_date: str = "2012-12-24") -> pd.DataFrame:
    end = pd.Timestamp(f"{end_date} 23:00:00")
    ts = pd.date_range(end=end, periods=days * 24, freq="1h")
    hrs = ts.hour.to_numpy()
    is_wd = (ts.day_of_week < 5).astype(int)
    # Bimodal commuter peak on weekdays, midday peak on weekends
    cnt = np.where(
        is_wd == 1,
        25.0 + 320.0 * np.exp(-((hrs - 8) ** 2) / 3.0) + 380.0 * np.exp(-((hrs - 17) ** 2) / 3.5),
        20.0 + 250.0 * np.exp(-((hrs - 13) ** 2) / 8.0),
    )
    return pd.DataFrame({"timestamp": ts, "cnt": np.round(cnt, 1)})


def test_explanations_switch_with_model_and_reconcile() -> None:
    history = _make_history_with_holiday(days=35, end_date="2012-12-17")
    target_date = "2012-12-18"
    origin = get_forecast_origin(target_date)

    cfg = FeatureConfig(lags=(24, 168), include_rolling_stats=True)
    ml_model = HistGBRForecaster(feature_config=cfg, history_days=28, max_iter=40).fit(
        history, origin
    )
    base_model = SeasonalNaiveBaseline().fit(history, origin)
    cls_model = ClassicalMSTLArimaForecaster(history_days=28).fit(history, origin)

    ml_fc = ml_model.predict_day(history, target_date, origin)
    base_fc = base_model.predict_day(history, target_date, origin)
    cls_fc = cls_model.predict_day(history, target_date, origin)

    ml_exp = generate_model_explanation(ml_model, ml_fc, history, target_date)
    base_exp = generate_model_explanation(base_model, base_fc, history, target_date)
    cls_exp = generate_model_explanation(cls_model, cls_fc, history, target_date)

    # Exact TreeSHAP reconciliation within numerical tolerance
    assert ml_exp.reconciliation_abs_error is not None
    assert ml_exp.reconciliation_abs_error < 1e-2

    # Top-3 peaks returned
    assert len(ml_exp.peak_hours) == 3
    assert len(base_exp.peak_hours) == 3
    assert len(cls_exp.peak_hours) == 3

    # Switching models changes explanations
    assert ml_exp.selected_model != base_exp.selected_model
    assert ml_exp.daily_summary_text != base_exp.daily_summary_text
    assert cls_exp.daily_summary_text != ml_exp.daily_summary_text

    # No internal technical identifiers leak into operator text
    for exp in (ml_exp, base_exp, cls_exp):
        assert_no_technical_jargon(exp.daily_summary_text)
        for peak in exp.peak_hours:
            assert_no_technical_jargon(peak.summary_text)


def test_jargon_guard_catches_raw_variables() -> None:
    with pytest.raises(ValueError, match="leaked internal identifier"):
        assert_no_technical_jargon("Forecast driven by lag_168 and hum.")


def test_perturbation_validation_passes_for_fitted_histgbr() -> None:
    history = _make_history_with_holiday(days=35, end_date="2012-12-17")
    target_date = "2012-12-18"
    origin = get_forecast_origin(target_date)

    cfg = FeatureConfig(lags=(24, 168), include_rolling_stats=True)
    ml_model = HistGBRForecaster(feature_config=cfg, history_days=28, max_iter=50).fit(
        history, origin
    )
    ml_fc = ml_model.predict_day(history, target_date, origin)
    report = validate_histgbr_perturbations(
        ml_model,
        ml_fc.metadata["features"],
        ml_fc.timestamps,
        history=history,
    )
    assert report.total_checks >= 5
    assert report.passed_checks >= 1
    assert any(
        r.perturbation_mode == "history_consistent" and r.status == "PASS" for r in report.results
    )
    assert any(r.status == "INVALID_TEST" for r in report.results)


def test_holiday_uncertainty_flag_and_recommendation_scope() -> None:
    history = _make_history_with_holiday(days=42, end_date="2012-12-24")
    # Calibration DataFrame from synthetic pre-test predictions with spread across days
    cal_df = pd.DataFrame(
        {
            "target_hour": list(range(24)) * 5,
            "predicted_demand": [150.0] * 120,
            "actual_demand": [150.0 + ((i // 24) - 2) * 12.0 for i in range(120)],
        }
    )
    calibrator = ResidualCalibrator.fit_from_validation_predictions(cal_df)
    assert 0.5 <= calibrator.empirical_coverage_80 <= 1.0

    # Christmas Day 2012-12-25 is a known public holiday -> must trigger High Uncertainty
    target_date = "2012-12-25"
    origin = get_forecast_origin(target_date)
    base_model = SeasonalNaiveBaseline().fit(history, origin)
    fc = base_model.predict_day(history, target_date, origin)
    exp = generate_model_explanation(base_model, fc, history, target_date)

    rel = calibrator.assess_target_day(
        history=history,
        target_date=target_date,
        forecast_origin=origin,
        predictions=fc.predictions,
    )
    assert rel.is_unusual_day is True
    assert rel.reliability_level == "High Uncertainty"
    assert any("holiday" in r.lower() for r in rel.reasons)
    assert len(rel.hourly_intervals) == 24

    rec = generate_operational_recommendations(fc.predictions, exp, rel)
    assert len(rec.peak_windows) == 3
    assert "not indicate station-level inventory" in rec.scope_limitation.lower()

    # Verify out-of-sample coverage evaluation method
    oos = calibrator.evaluate_interval_coverage(cal_df)
    assert oos["n_observed"] == 120
    assert 0.5 <= oos["empirical_coverage_80"] <= 1.0
    assert oos["mean_interval_width"] > 0.0
