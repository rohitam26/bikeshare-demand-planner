"""Integration and smoke tests for unified prediction service and Streamlit app."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mobility_demand.explainability import assert_no_technical_jargon
from mobility_demand.forecasting.prediction_service import (
    build_selectable_model,
    compute_peak_table_rows,
    create_forecast_package_for_day,
)
from mobility_demand.recommendations import (
    CALIBRATED_MEAN_INTERVAL_WIDTH_BASELINE,
    assess_operational_readiness,
    build_dispatch_sheet_dataframe,
)
from mobility_demand.uncertainty import (
    DayReliabilityAssessment,
    HourlyUncertaintyInterval,
    ResidualCalibrator,
)


def _make_sample_full_df(days: int = 45) -> pd.DataFrame:
    ts = pd.date_range("2012-11-17 00:00:00", periods=days * 24, freq="1h")
    hrs = ts.hour.to_numpy()
    is_wd = (ts.day_of_week < 5).astype(int)
    cnt = np.where(
        is_wd == 1,
        30.0 + 280.0 * np.exp(-((hrs - 8) ** 2) / 3.0) + 340.0 * np.exp(-((hrs - 17) ** 2) / 3.5),
        20.0 + 210.0 * np.exp(-((hrs - 13) ** 2) / 8.0),
    )
    return pd.DataFrame({"timestamp": ts, "cnt": np.round(cnt, 1)})


def test_prediction_service_switches_all_three_models() -> None:
    df = _make_sample_full_df(45)
    cal_df = pd.DataFrame(
        {
            "target_hour": list(range(24)) * 3,
            "predicted_demand": [140.0] * 72,
            "actual_demand": [155.0 if i % 2 == 0 else 125.0 for i in range(72)],
        }
    )
    calibrator = ResidualCalibrator.fit_from_validation_predictions(cal_df)
    target_date = "2012-12-25"

    packages = {}
    for key in ("hist_gradient_boosting", "seasonal_naive_weekly", "classical_mstl_arima"):
        model = build_selectable_model(key)
        pkg = create_forecast_package_for_day(
            full_df=df,
            target_date=target_date,
            model=model,
            calibrator=calibrator,
            include_actuals=True,
        )
        assert len(pkg.forecast.predictions) == 24
        assert len(pkg.explanation.peak_hours) == 3
        assert pkg.reliability.is_unusual_day is True
        assert len(pkg.recommendation.action_items) >= 1
        packages[key] = pkg

    # Model switch updates both predictions and explanations
    assert (
        packages["hist_gradient_boosting"].explanation.daily_summary_text
        != packages["seasonal_naive_weekly"].explanation.daily_summary_text
    )
    assert packages["hist_gradient_boosting"].perturbation_validation is not None
    assert packages["seasonal_naive_weekly"].perturbation_validation is None

    peaks = compute_peak_table_rows(
        packages["hist_gradient_boosting"].forecast.predictions,
        packages["hist_gradient_boosting"].forecast.timestamps,
    )
    assert len(peaks) == 3
    assert peaks[0]["Rank"] == 1


def test_future_date_returns_predictions_without_fabricated_actuals() -> None:
    df = _make_sample_full_df(45)  # ends 2012-12-31
    cal_df = pd.DataFrame(
        {
            "target_hour": list(range(24)) * 3,
            "predicted_demand": [140.0] * 72,
            "actual_demand": [150.0] * 72,
        }
    )
    calibrator = ResidualCalibrator.fit_from_validation_predictions(cal_df)
    future_pkg = create_forecast_package_for_day(
        full_df=df,
        target_date="2013-01-01",
        model=build_selectable_model("hist_gradient_boosting"),
        calibrator=calibrator,
        include_actuals=True,
    )
    assert len(future_pkg.forecast.predictions) == 24
    assert future_pkg.actual_hourly == {}


def test_verifyme_readiness_peak_buffers_and_dispatch_csv_export() -> None:
    # 1. VerifyMe readiness threshold logic: Normal narrow -> AUTO-DISPATCH READY; Wide or Holiday -> HUMAN REVIEW
    normal_rel = DayReliabilityAssessment(
        forecast_date="2012-12-04",
        forecast_origin="2012-12-03 23:00",
        reliability_level="Normal",
        is_unusual_day=False,
        reasons=[],
        operator_message="Normal conditions.",
        calibration_empirical_coverage_80=0.7851,
        hourly_intervals=[
            HourlyUncertaintyInterval(
                hour=h, lower_80=100.0, upper_80=200.0, expected_abs_error=25.0
            )
            for h in range(24)
        ],
    )
    ready = assess_operational_readiness(normal_rel)
    assert ready.status == "AUTO-DISPATCH READY"
    assert ready.mean_interval_width == 100.0

    wide_rel = normal_rel.model_copy(
        update={
            "hourly_intervals": [
                HourlyUncertaintyInterval(
                    hour=h,
                    lower_80=50.0,
                    upper_80=50.0 + CALIBRATED_MEAN_INTERVAL_WIDTH_BASELINE + 25.0,
                    expected_abs_error=60.0,
                )
                for h in range(24)
            ]
        }
    )
    wide_review = assess_operational_readiness(wide_rel)
    assert wide_review.status == "HUMAN DISPATCH REVIEW REQUIRED"
    assert "exceeds calibrated baseline" in wide_review.reason

    # 2. Holiday forecast package + missing actual gap + peak buffer checks
    df = _make_sample_full_df(45)
    # Remove hour 3 on Christmas Day to simulate documented missing observation gap
    df_gap = df[df["timestamp"] != pd.Timestamp("2012-12-25 03:00:00")].copy()
    cal_df = pd.DataFrame(
        {
            "target_hour": list(range(24)) * 3,
            "predicted_demand": [140.0] * 72,
            "actual_demand": [175.0 if i % 2 == 0 else 105.0 for i in range(72)],
        }
    )
    calibrator = ResidualCalibrator.fit_from_validation_predictions(cal_df)

    hol_pkg = create_forecast_package_for_day(
        full_df=df_gap,
        target_date="2012-12-25",
        model=build_selectable_model("hist_gradient_boosting"),
        calibrator=calibrator,
        include_actuals=True,
    )
    assert hol_pkg.recommendation.readiness is not None
    assert hol_pkg.recommendation.readiness.status == "HUMAN DISPATCH REVIEW REQUIRED"

    buffers = hol_pkg.recommendation.peak_buffers
    assert len(buffers) == 3
    assert [b.rank for b in buffers] == [1, 2, 3]
    for b in buffers:
        assert b.q90_upper >= b.q10_lower
        assert b.upper_buffer == round(max(0.0, b.q90_upper - b.expected_rentals), 1)
    assert "not a station-level" in hol_pkg.recommendation.buffer_heuristic_disclaimer.lower() or (
        "station inventory" in hol_pkg.recommendation.buffer_heuristic_disclaimer.lower()
    )

    # 3. Dispatch sheet CSV handles gap hours and future unavailable actuals without fabrication
    sheet = build_dispatch_sheet_dataframe(
        forecast=hol_pkg.forecast,
        explanation=hol_pkg.explanation,
        reliability=hol_pkg.reliability,
        recommendation=hol_pkg.recommendation,
        actual_hourly=hol_pkg.actual_hourly,
    )
    expected_cols = [
        "forecast_date",
        "hour",
        "predicted_rentals",
        "q10",
        "q90",
        "actual_rentals",
        "peak_hour_rank",
        "is_peak_hour",
        "operational_driver",
        "reliability_status",
        "readiness_status",
    ]
    assert list(sheet.columns) == expected_cols
    assert len(sheet) == 24
    assert int(sheet["is_peak_hour"].sum()) == 3
    assert set(sheet["peak_hour_rank"].dropna().astype(int)) == {1, 2, 3}
    assert pd.isna(sheet.loc[sheet["hour"] == 3, "actual_rentals"].iloc[0])
    assert int(sheet["actual_rentals"].notna().sum()) == 23
    for driver_text in sheet["operational_driver"]:
        assert_no_technical_jargon(driver_text)

    csv_text = sheet.to_csv(index=False)
    assert "2012-12-25,3," in csv_text  # Missing gap hour keeps empty actual cell

    fut_pkg = create_forecast_package_for_day(
        full_df=df,
        target_date="2013-01-01",
        model=build_selectable_model("hist_gradient_boosting"),
        calibrator=calibrator,
        include_actuals=True,
    )
    fut_sheet = build_dispatch_sheet_dataframe(
        forecast=fut_pkg.forecast,
        explanation=fut_pkg.explanation,
        reliability=fut_pkg.reliability,
        recommendation=fut_pkg.recommendation,
        actual_hourly=fut_pkg.actual_hourly,
    )
    assert len(fut_sheet) == 24
    assert fut_sheet["actual_rentals"].isna().all()
