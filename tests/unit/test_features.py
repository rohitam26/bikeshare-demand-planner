"""Unit tests for chronological splitting, calendar encoding, and lag features."""

from __future__ import annotations

import pandas as pd
import pytest

from mobility_demand.features import (
    FeatureConfig,
    build_features,
    build_known_calendar_frame,
    build_training_dataset,
)
from mobility_demand.forecasting.splits import (
    get_forecast_origin,
    get_target_day_timestamps,
    split_final_test_days,
)


def _synthetic_hourly_df(days: int = 40) -> pd.DataFrame:
    ts = pd.date_range("2012-10-01 00:00:00", periods=days * 24, freq="1h")
    # Deterministic count pattern encoding day index and hour
    cnt = [(i // 24) * 10 + (i % 24) + 1 for i in range(len(ts))]
    return pd.DataFrame(
        {
            "timestamp": ts,
            "dteday": ts.strftime("%Y-%m-%d"),
            "hr": ts.hour,
            "cnt": cnt,
            "temp": 0.45,
            "hum": 0.60,
            "windspeed": 0.15,
            "weathersit": 1,
        }
    )


def test_split_final_28_days_chronological() -> None:
    df = _synthetic_hourly_df(days=40)
    split = split_final_test_days(df, test_days=28)
    assert len(split.test_dates) == 28
    assert split.pre_test_end_timestamp < split.test_start_timestamp
    assert len(split.test_df) == 28 * 24
    assert len(split.pre_test_df) == 12 * 24


def test_calendar_frame_matches_uci_encoding() -> None:
    # 2012-12-25 is a Tuesday (UCI weekday=2) and a holiday (workingday=0)
    ts = get_target_day_timestamps("2012-12-25")
    cal = build_known_calendar_frame(ts)
    assert len(cal) == 24
    assert (cal["weekday"] == 2).all()
    assert (cal["holiday"] == 1).all()
    assert (cal["workingday"] == 0).all()
    assert (cal["season"] == 1).all()
    assert (cal["yr"] == 1).all()


def test_lag_lookup_respects_timestamps_across_missing_hours() -> None:
    df = _synthetic_hourly_df(days=20)
    target_date = "2012-10-20"
    origin = get_forecast_origin(target_date)
    target_ts = get_target_day_timestamps(target_date)

    # Drop one hour 24h before 2012-10-20 03:00 to verify fallback instead of index shift
    hist = df[df["timestamp"] <= origin].copy()
    missing_ts = pd.Timestamp("2012-10-19 03:00:00")
    hist_with_gap = hist[hist["timestamp"] != missing_ts].copy()

    result = build_features(hist_with_gap, target_ts, origin)
    # 08:00 lag_24h must still align exactly with 2012-10-19 08:00:00 despite 03:00 gap
    expected_08_lag24 = float(
        hist.loc[hist["timestamp"] == pd.Timestamp("2012-10-19 08:00:00"), "cnt"].iloc[0]
    )
    assert result.features.loc[8, "lag_24h"] == pytest.approx(expected_08_lag24)
    # 03:00 missing lag_24h falls back to lag_168h (2012-10-13 03:00:00)
    expected_03_lag168 = float(
        hist.loc[hist["timestamp"] == pd.Timestamp("2012-10-13 03:00:00"), "cnt"].iloc[0]
    )
    assert result.features.loc[3, "lag_24h"] == pytest.approx(expected_03_lag168)


def test_build_training_dataset_matches_single_origin_builder() -> None:
    df = _synthetic_hourly_df(days=20)
    cfg = FeatureConfig(lags=(24, 168), include_rolling_stats=True)
    X, y, meta = build_training_dataset(df, config=cfg, min_history_days=14)

    first_date = meta["date"].iloc[0]
    origin = get_forecast_origin(first_date)
    hist = df[df["timestamp"] <= origin]
    day_ts = pd.DatetimeIndex(df[df["dteday"] == first_date]["timestamp"])
    single = build_features(hist, day_ts, origin, config=cfg)

    pd.testing.assert_frame_equal(X.iloc[:24].reset_index(drop=True), single.features)
    assert len(y) == len(X) == 6 * 24
