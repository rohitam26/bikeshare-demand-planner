"""Formal forecast-origin feature availability contract and leakage guards."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import pandas as pd


class LeakageError(ValueError):
    """Raised when future, target-day, or unavailable forecast-time data is supplied."""


class FeatureAvailability(StrEnum):
    KNOWN_IN_ADVANCE = "known_in_advance"
    DERIVED_FROM_HISTORY = "derived_from_history"
    UNAVAILABLE_AT_ORIGIN = "unavailable_at_origin"
    EVALUATION_ONLY = "evaluation_only"


FORBIDDEN_TARGET_OBSERVED_COLUMNS: frozenset[str] = frozenset(
    {
        "temp",
        "atemp",
        "hum",
        "windspeed",
        "weathersit",
        "casual",
        "registered",
        "cnt",
    }
)

FEATURE_AVAILABILITY_CATALOG: dict[str, FeatureAvailability] = {
    "hr": FeatureAvailability.KNOWN_IN_ADVANCE,
    "weekday": FeatureAvailability.KNOWN_IN_ADVANCE,
    "mnth": FeatureAvailability.KNOWN_IN_ADVANCE,
    "season": FeatureAvailability.KNOWN_IN_ADVANCE,
    "yr": FeatureAvailability.KNOWN_IN_ADVANCE,
    "day_of_year": FeatureAvailability.KNOWN_IN_ADVANCE,
    "is_weekend": FeatureAvailability.KNOWN_IN_ADVANCE,
    "holiday": FeatureAvailability.KNOWN_IN_ADVANCE,
    "workingday": FeatureAvailability.KNOWN_IN_ADVANCE,
    "hr_sin": FeatureAvailability.KNOWN_IN_ADVANCE,
    "hr_cos": FeatureAvailability.KNOWN_IN_ADVANCE,
    "weekday_sin": FeatureAvailability.KNOWN_IN_ADVANCE,
    "weekday_cos": FeatureAvailability.KNOWN_IN_ADVANCE,
    "doy_sin": FeatureAvailability.KNOWN_IN_ADVANCE,
    "doy_cos": FeatureAvailability.KNOWN_IN_ADVANCE,
    "lag_24h": FeatureAvailability.DERIVED_FROM_HISTORY,
    "lag_48h": FeatureAvailability.DERIVED_FROM_HISTORY,
    "lag_72h": FeatureAvailability.DERIVED_FROM_HISTORY,
    "lag_168h": FeatureAvailability.DERIVED_FROM_HISTORY,
    "lag_336h": FeatureAvailability.DERIVED_FROM_HISTORY,
    "same_hour_rolling_mean_4w": FeatureAvailability.DERIVED_FROM_HISTORY,
    "same_hour_rolling_std_4w": FeatureAvailability.DERIVED_FROM_HISTORY,
    "recent_24h_mean": FeatureAvailability.DERIVED_FROM_HISTORY,
    "recent_24h_std": FeatureAvailability.DERIVED_FROM_HISTORY,
    "recent_7d_mean": FeatureAvailability.DERIVED_FROM_HISTORY,
    "recent_28d_mean": FeatureAvailability.DERIVED_FROM_HISTORY,
    "recent_trend_7d_vs_28d": FeatureAvailability.DERIVED_FROM_HISTORY,
    "temp": FeatureAvailability.UNAVAILABLE_AT_ORIGIN,
    "atemp": FeatureAvailability.UNAVAILABLE_AT_ORIGIN,
    "hum": FeatureAvailability.UNAVAILABLE_AT_ORIGIN,
    "windspeed": FeatureAvailability.UNAVAILABLE_AT_ORIGIN,
    "weathersit": FeatureAvailability.UNAVAILABLE_AT_ORIGIN,
    "casual": FeatureAvailability.EVALUATION_ONLY,
    "registered": FeatureAvailability.EVALUATION_ONLY,
    "cnt": FeatureAvailability.EVALUATION_ONLY,
}


@dataclass(frozen=True)
class ForecastOriginProvenance:
    """Immutable cutoff metadata attached to a built feature matrix."""

    forecast_origin: pd.Timestamp
    history_max_timestamp: pd.Timestamp
    target_min_timestamp: pd.Timestamp
    target_max_timestamp: pd.Timestamp
    history_rows: int
    target_rows: int
    excluded_target_columns: tuple[str, ...]


def assert_forecast_origin_integrity(
    history: pd.DataFrame,
    target_timestamps: pd.DatetimeIndex,
    forecast_origin: pd.Timestamp,
) -> ForecastOriginProvenance:
    """Validate that ``history`` contains zero rows past ``forecast_origin`` and
    all ``target_timestamps`` strictly follow ``forecast_origin``."""
    if history.empty:
        raise ValueError("Historical DataFrame cannot be empty.")
    if "timestamp" not in history.columns or "cnt" not in history.columns:
        raise ValueError("Historical DataFrame must contain 'timestamp' and 'cnt' columns.")
    if len(target_timestamps) == 0:
        raise ValueError("target_timestamps cannot be empty.")

    origin = pd.Timestamp(forecast_origin)
    hist_ts = pd.to_datetime(history["timestamp"])
    max_hist_ts = hist_ts.max()
    if max_hist_ts > origin:
        raise LeakageError(
            f"History contains observations at {max_hist_ts} after forecast_origin {origin}."
        )

    tgt_ts = pd.DatetimeIndex(pd.to_datetime(target_timestamps))
    min_tgt_ts = tgt_ts.min()
    max_tgt_ts = tgt_ts.max()
    if min_tgt_ts <= origin:
        raise LeakageError(
            f"Target timestamp {min_tgt_ts} is not strictly after forecast_origin {origin}."
        )

    return ForecastOriginProvenance(
        forecast_origin=origin,
        history_max_timestamp=max_hist_ts,
        target_min_timestamp=min_tgt_ts,
        target_max_timestamp=max_tgt_ts,
        history_rows=int(len(history)),
        target_rows=int(len(tgt_ts)),
        excluded_target_columns=tuple(sorted(FORBIDDEN_TARGET_OBSERVED_COLUMNS)),
    )


def get_forecast_origin(target_date: str | pd.Timestamp) -> pd.Timestamp:
    """Return the forecast origin (23:00 on the day before ``target_date``)."""
    day_start = pd.Timestamp(target_date).normalize()
    return day_start - pd.Timedelta(hours=1)


def get_target_day_timestamps(target_date: str | pd.Timestamp) -> pd.DatetimeIndex:
    """Return the 24 hourly timestamps (00:00..23:00) for ``target_date``."""
    day_start = pd.Timestamp(target_date).normalize()
    return pd.date_range(start=day_start, periods=24, freq="1h")
