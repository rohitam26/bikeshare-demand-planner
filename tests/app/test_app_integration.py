"""Integration and smoke tests for unified prediction service and Streamlit app."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mobility_demand.forecasting.prediction_service import (
    build_selectable_model,
    compute_peak_table_rows,
    create_forecast_package_for_day,
)
from mobility_demand.uncertainty import ResidualCalibrator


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
