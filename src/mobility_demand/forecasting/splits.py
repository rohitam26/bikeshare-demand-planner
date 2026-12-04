"""Chronological data splitting and forecast-origin helpers."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ChronologicalSplit:
    """Leakage-free chronological split separating pre-test history and 28-day holdout."""

    pre_test_df: pd.DataFrame
    test_df: pd.DataFrame
    test_dates: list[str]
    pre_test_end_timestamp: pd.Timestamp
    test_start_timestamp: pd.Timestamp
    test_end_timestamp: pd.Timestamp


def split_final_test_days(df: pd.DataFrame, test_days: int = 28) -> ChronologicalSplit:
    """Reserve the final ``test_days`` calendar dates as an untouched chronological holdout."""
    if df.empty:
        raise ValueError("Cannot split an empty DataFrame.")
    if test_days < 1:
        raise ValueError("test_days must be >= 1.")

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work = work.sort_values("timestamp").reset_index(drop=True)
    work["date_str"] = work["timestamp"].dt.strftime("%Y-%m-%d")

    unique_dates = sorted(work["date_str"].unique())
    if len(unique_dates) <= test_days:
        raise ValueError(
            f"Dataset has only {len(unique_dates)} dates; cannot reserve {test_days} test days."
        )

    test_dates = unique_dates[-test_days:]
    test_start_date = test_dates[0]

    pre_test_mask = work["date_str"] < test_start_date
    test_mask = work["date_str"] >= test_start_date

    pre_test_df = work.loc[pre_test_mask].drop(columns=["date_str"]).reset_index(drop=True)
    test_df = work.loc[test_mask].drop(columns=["date_str"]).reset_index(drop=True)

    return ChronologicalSplit(
        pre_test_df=pre_test_df,
        test_df=test_df,
        test_dates=test_dates,
        pre_test_end_timestamp=pre_test_df["timestamp"].max(),
        test_start_timestamp=test_df["timestamp"].min(),
        test_end_timestamp=test_df["timestamp"].max(),
    )


def get_forecast_origin(target_date: str | pd.Timestamp) -> pd.Timestamp:
    """Return the forecast origin (23:00 on the day before ``target_date``)."""
    day_start = pd.Timestamp(target_date).normalize()
    return day_start - pd.Timedelta(hours=1)


def get_target_day_timestamps(target_date: str | pd.Timestamp) -> pd.DatetimeIndex:
    """Return the 24 hourly timestamps (00:00..23:00) for ``target_date``."""
    day_start = pd.Timestamp(target_date).normalize()
    return pd.date_range(start=day_start, periods=24, freq="1h")
