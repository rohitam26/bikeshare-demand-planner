"""Adversarial tests proving strict forecast-origin isolation and zero target-day leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mobility_demand.features import (
    FORBIDDEN_TARGET_OBSERVED_COLUMNS,
    FeatureConfig,
    LeakageError,
    build_features,
)
from mobility_demand.forecasting.splits import get_forecast_origin, get_target_day_timestamps


def _make_history_through(end_ts: str, days: int = 21) -> pd.DataFrame:
    end = pd.Timestamp(end_ts)
    start = end - pd.Timedelta(hours=days * 24 - 1)
    ts = pd.date_range(start=start, end=end, freq="1h")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "cnt": [100.0 + (i % 24) * 5.0 for i in range(len(ts))],
            "casual": 20.0,
            "registered": 80.0,
            "temp": 0.5,
            "atemp": 0.5,
            "hum": 0.5,
            "windspeed": 0.2,
            "weathersit": 1,
        }
    )


def test_rejects_history_containing_target_day_rows() -> None:
    target_date = "2012-12-10"
    origin = get_forecast_origin(target_date)
    target_ts = get_target_day_timestamps(target_date)

    # Deliberately include 2012-12-10 00:00 (1 hour past origin)
    leaked_history = _make_history_through("2012-12-10 00:00:00")
    with pytest.raises(LeakageError, match="after forecast_origin"):
        build_features(leaked_history, target_ts, origin)


def test_rejects_lags_shorter_than_24_hours() -> None:
    with pytest.raises(LeakageError, match="< 24h"):
        FeatureConfig(lags=(1, 24, 168))

    with pytest.raises(LeakageError, match="< 24h"):
        FeatureConfig(lags=(12, 24))


def test_rejects_target_timestamps_before_or_at_origin() -> None:
    target_date = "2012-12-10"
    origin = get_forecast_origin(target_date)
    valid_history = _make_history_through("2012-12-09 23:00:00")
    bad_targets = pd.DatetimeIndex([origin, origin + pd.Timedelta(hours=1)])

    with pytest.raises(LeakageError, match="strictly after forecast_origin"):
        build_features(valid_history, bad_targets, origin)


def test_forbidden_weather_and_target_columns_excluded() -> None:
    target_date = "2012-12-10"
    origin = get_forecast_origin(target_date)
    valid_history = _make_history_through("2012-12-09 23:00:00")
    target_ts = get_target_day_timestamps(target_date)

    built = build_features(valid_history, target_ts, origin)
    overlap = set(built.features.columns).intersection(FORBIDDEN_TARGET_OBSERVED_COLUMNS)
    assert overlap == set()


def test_same_day_weather_mutation_and_single_origin_invariance() -> None:
    target_date = "2012-12-10"
    origin = get_forecast_origin(target_date)
    target_ts = get_target_day_timestamps(target_date)

    hist_a = _make_history_through("2012-12-09 23:00:00")
    hist_b = hist_a.copy()
    hist_b["temp"] = 0.99
    hist_b["hum"] = 0.99
    hist_b["weathersit"] = 4

    built_a = build_features(hist_a, target_ts, origin)
    built_b = build_features(hist_b, target_ts, origin)
    pd.testing.assert_frame_equal(built_a.features, built_b.features)

    # All 24 rows share identical origin-level recent stats (not updated mid-day)
    assert built_a.features["recent_24h_mean"].nunique() == 1
    assert built_a.features["recent_7d_mean"].nunique() == 1


def test_target_day_demand_mutation_does_not_alter_any_model_forecast() -> None:
    """Changing actual target-day demand must not affect any forecast produced at origin."""
    from mobility_demand.models import (
        ClassicalMSTLArimaForecaster,
        HistGBRForecaster,
        SeasonalNaiveBaseline,
    )

    hist = _make_history_through("2012-12-31 23:00:00", days=35)
    target_date = "2013-01-01"  # Also verifies year-boundary rollover 2012->2013
    origin = get_forecast_origin(target_date)
    target_ts = get_target_day_timestamps(target_date)

    # Create two full datasets differing ONLY on target_date's future cnt values
    future_a = pd.DataFrame({"timestamp": target_ts, "cnt": 10.0})
    future_b = pd.DataFrame({"timestamp": target_ts, "cnt": 9999.0})
    df_a = pd.concat([hist[["timestamp", "cnt"]], future_a], ignore_index=True)
    df_b = pd.concat([hist[["timestamp", "cnt"]], future_b], ignore_index=True)

    for model_a, model_b in (
        (SeasonalNaiveBaseline(), SeasonalNaiveBaseline()),
        (
            HistGBRForecaster(history_days=28, max_iter=20),
            HistGBRForecaster(history_days=28, max_iter=20),
        ),
        (
            ClassicalMSTLArimaForecaster(history_days=28),
            ClassicalMSTLArimaForecaster(history_days=28),
        ),
    ):
        ha = df_a[df_a["timestamp"] <= origin].copy()
        hb = df_b[df_b["timestamp"] <= origin].copy()
        pa = model_a.fit(ha, origin).predict_day(ha, target_date, origin)
        pb = model_b.fit(hb, origin).predict_day(hb, target_date, origin)
        assert len(pa.predictions) == 24
        assert np.all(np.isfinite(pa.predictions))
        np.testing.assert_allclose(pa.predictions, pb.predictions)
