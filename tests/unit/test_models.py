"""Unit tests for Seasonal Naive, HistGBR, and Classical MSTL+ARIMA models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mobility_demand.features.builder import FeatureConfig
from mobility_demand.features.contract import LeakageError
from mobility_demand.forecasting.splits import get_forecast_origin
from mobility_demand.models import (
    ClassicalMSTLArimaForecaster,
    HistGBRForecaster,
    SeasonalNaiveBaseline,
    create_default_models,
)


def _make_multiweek_history(days: int = 35, end_date: str = "2012-12-03") -> pd.DataFrame:
    end = pd.Timestamp(f"{end_date} 23:00:00")
    ts = pd.date_range(end=end, periods=days * 24, freq="1h")
    hours = ts.hour.to_numpy()
    weekdays = ts.day_of_week.to_numpy()
    # Realistic deterministic daily + weekly pattern
    cnt = (
        50.0
        + 120.0 * np.sin(np.pi * np.clip(hours - 6, 0, 16) / 16.0)
        + np.where(weekdays < 5, 40.0, -15.0)
    )
    return pd.DataFrame({"timestamp": ts, "cnt": np.round(cnt, 1)})


def test_seasonal_naive_exact_lag_168_and_fallback() -> None:
    history = _make_multiweek_history(days=21, end_date="2012-12-03")
    target_date = "2012-12-04"
    origin = get_forecast_origin(target_date)

    model = SeasonalNaiveBaseline().fit(history, origin)
    out = model.predict_day(history, target_date, origin)

    assert len(out.predictions) == 24
    expected_h10 = float(
        history.loc[history["timestamp"] == pd.Timestamp("2012-11-27 10:00:00"), "cnt"].iloc[0]
    )
    assert out.predictions[10] == pytest.approx(expected_h10)
    assert out.metadata["hour_records"][10]["source"] == "same_hour_last_week"

    # Drop t-168h at hour 3 to test documented fallback
    gap_history = history[history["timestamp"] != pd.Timestamp("2012-11-27 03:00:00")].copy()
    out_gap = model.predict_day(gap_history, target_date, origin)
    assert out_gap.metadata["hour_records"][3]["source"] == "same_hour_two_weeks_ago_fallback"


def test_histgbr_fit_predict_and_reproducibility() -> None:
    history = _make_multiweek_history(days=30, end_date="2012-12-03")
    target_date = "2012-12-04"
    origin = get_forecast_origin(target_date)
    cfg = FeatureConfig(lags=(24, 168), include_rolling_stats=True)

    m1 = HistGBRForecaster(feature_config=cfg, history_days=28, max_iter=30, random_seed=42).fit(
        history, origin
    )
    m2 = HistGBRForecaster(feature_config=cfg, history_days=28, max_iter=30, random_seed=42).fit(
        history, origin
    )

    p1 = m1.predict_day(history, target_date, origin)
    p2 = m2.predict_day(history, target_date, origin)
    assert len(p1.predictions) == 24
    assert np.all(p1.predictions >= 0.0)
    np.testing.assert_allclose(p1.predictions, p2.predictions)


def test_classical_mstl_arima_fit_predict_and_origin_guard() -> None:
    history = _make_multiweek_history(days=35, end_date="2012-12-03")
    target_date = "2012-12-04"
    origin = get_forecast_origin(target_date)

    model = ClassicalMSTLArimaForecaster(history_days=28).fit(history, origin)
    out = model.predict_day(history, target_date, origin)
    assert len(out.predictions) == 24
    assert np.all(out.predictions >= 0.0)
    assert len(out.metadata["daily_seasonal_component"]) == 24
    assert len(out.metadata["weekly_seasonal_component"]) == 24

    # Origin mismatch raises LeakageError
    with pytest.raises(LeakageError):
        model.predict_day(history, "2012-12-05", get_forecast_origin("2012-12-05"))


def test_registry_contains_three_models() -> None:
    models = create_default_models()
    assert set(models.keys()) == {
        "seasonal_naive_weekly",
        "hist_gradient_boosting",
        "classical_mstl_arima",
    }
